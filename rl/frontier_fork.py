"""Online Self-Forking Counterfactual RL (frontier-fork/v1).

Extracts physically stable intermediate milestone simulator states (.npy) from the
policy's own failed fresh rollouts (subgoal completion, physical progress, or
pre-grasp proximity — with gripper open/stable) and forks G=4 counterfactual rollout
groups directly from those states via post-calibration MuJoCo state restoration.

Key design invariants:
- Zero teacher demonstrations and zero per-task hand-written reward ladders.
- All forked rollouts keep their parent's fresh seed (>= 1000) and run with a fresh,
  un-compacted conversation context + clean free-space contact calibration.
- Per-task difficulty EMA is updated ONLY from fresh (K=0, non-fork) episodes so fork
  success rates never distort true end-to-end task difficulty.
- Mastered forks (>= retire_success_rate) are retired and unrecoverable dead forks
  (0 successes after evict_zero_trials) are automatically evicted.
"""
from __future__ import annotations

import hashlib
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "frontier-fork/v1"
SKIP_VERDICTS = ("infrastructure_error", "replay_infidelity")

DEFAULT_FRONTIER_SPEC: dict[str, Any] = {
    "fork_fraction": 0.5,
    "min_pool_size": 4,
    "max_pool_size": 256,
    "max_per_task": 12,
    "retire_success_rate": 0.75,
    "retire_min_trials": 4,
    "evict_zero_trials": 8,
    "max_fork_trials": 16,
    "difficulty_alpha": 1.0,
    "min_task_weight": 0.20,
    "ema_alpha": 0.10,
    "extract_max_task_sr": 0.85,
    "min_closure": 0.25,
    "min_joint_closure": 0.20,
    "pre_grasp_eef_m": 0.14,
    "min_grip_open": 0.50,
    "min_request_index": 2,
    "frontier_horizon": 40,
    "all_fail_groups_only": False,
    "allow_progress": True,
    "allow_pre_grasp": True,
    "allow_fork_of_fork_non_subgoal": False,
    "max_fresh_reject_tries": 12,
}

TIER_PRIORITY: dict[str, float] = {
    "subgoal": 3.0,
    "progress": 1.5,
    "pre_grasp": 1.0,
}


def _is_number(value: Any) -> bool:
    return type(value) in (int, float)


def frontier_spec_error(spec: Any) -> str | None:
    """Validate a frontier_fork JSON config dict; return an error string or None."""
    if not isinstance(spec, dict):
        return "frontier_fork must be a JSON object"
    unknown = sorted(set(spec) - set(DEFAULT_FRONTIER_SPEC))
    if unknown:
        return f"frontier_fork has unknown keys: {unknown}"
    merged = {**DEFAULT_FRONTIER_SPEC, **spec}
    if not _is_number(merged["fork_fraction"]) or not 0.0 <= float(merged["fork_fraction"]) <= 1.0:
        return "frontier_fork.fork_fraction must be in [0, 1]"
    for key in ("min_pool_size", "max_pool_size", "max_per_task", "retire_min_trials",
                "evict_zero_trials", "max_fork_trials", "min_request_index", "max_fresh_reject_tries"):
        if type(merged[key]) is not int or merged[key] < 1:
            return f"frontier_fork.{key} must be an integer >= 1"
    if merged["max_per_task"] > merged["max_pool_size"]:
        return "frontier_fork.max_per_task must be <= max_pool_size"
    if not _is_number(merged["retire_success_rate"]) or not 0.0 < float(merged["retire_success_rate"]) <= 1.0:
        return "frontier_fork.retire_success_rate must be in (0, 1]"
    if not _is_number(merged["difficulty_alpha"]) or float(merged["difficulty_alpha"]) < 0.0:
        return "frontier_fork.difficulty_alpha must be >= 0"
    if not _is_number(merged["min_task_weight"]) or not 0.0 < float(merged["min_task_weight"]) <= 1.0:
        return "frontier_fork.min_task_weight must be in (0, 1]"
    if not _is_number(merged["ema_alpha"]) or not 0.0 < float(merged["ema_alpha"]) <= 1.0:
        return "frontier_fork.ema_alpha must be in (0, 1]"
    if not _is_number(merged["extract_max_task_sr"]) or not 0.0 < float(merged["extract_max_task_sr"]) <= 1.0:
        return "frontier_fork.extract_max_task_sr must be in (0, 1]"
    for key in ("min_closure", "min_joint_closure"):
        if not _is_number(merged[key]) or not 0.0 < float(merged[key]) <= 1.0:
            return f"frontier_fork.{key} must be in (0, 1]"
    if not _is_number(merged["pre_grasp_eef_m"]) or not 0.0 < float(merged["pre_grasp_eef_m"]) <= 0.5:
        return "frontier_fork.pre_grasp_eef_m must be in (0, 0.5]"
    if not _is_number(merged["min_grip_open"]) or not 0.0 <= float(merged["min_grip_open"]) <= 1.0:
        return "frontier_fork.min_grip_open must be in [0, 1]"
    fh = merged["frontier_horizon"]
    if fh is not None and (type(fh) is not int or fh < 4):
        return "frontier_fork.frontier_horizon must be null or an integer >= 4"
    for key in ("all_fail_groups_only", "allow_progress", "allow_pre_grasp", "allow_fork_of_fork_non_subgoal"):
        if type(merged[key]) is not bool:
            return f"frontier_fork.{key} must be a boolean"
    return None


def resolve_frontier_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    err = frontier_spec_error(dict(spec) if isinstance(spec, Mapping) else spec)
    if err:
        raise ValueError(err)
    out = {**DEFAULT_FRONTIER_SPEC, **spec}
    for key in ("fork_fraction", "retire_success_rate", "difficulty_alpha", "min_task_weight",
                "ema_alpha", "extract_max_task_sr", "min_closure", "min_joint_closure",
                "pre_grasp_eef_m", "min_grip_open"):
        out[key] = float(out[key])
    return out


def _mark_state_path(episode_dir: Path, request_index: int) -> Path | None:
    path = Path(episode_dir) / "mark_states" / f"req_{int(request_index)}.npy"
    try:
        if path.is_file() and path.stat().st_size > 0:
            return path
    except OSError:
        return None
    return None


def _unsatisfied_max_closure(row: Mapping[str, Any]) -> float:
    closures = row.get("goal_closure") or []
    sats = row.get("goal_sat") or []
    best = 0.0
    for idx, c in enumerate(closures):
        if idx < len(sats) and sats[idx]:
            continue
        if isinstance(c, (int, float)) and c > best:
            best = float(c)
    return best


def _is_stable_frontier_row(row: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    req = int(row.get("request_index") or 0)
    if req < int(spec["min_request_index"]):
        return False
    f = row.get("f") or {}
    if bool(f.get("all_sat")):
        return False
    grip_open = float(f.get("grip_open", 0.0))
    return grip_open >= float(spec["min_grip_open"])


def extract_frontier_candidate(
    episode_dir: str | Path,
    rows: list[dict[str, Any]],
    result: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    allow_non_subgoal: bool = True,
) -> dict[str, Any] | None:
    """Extract the highest-priority physically stable milestone from a failed episode.

    Priority:
      1. subgoal:   n_sat strictly increased above initial n_sat (and < n_goals), earliest stable mark at peak n_sat.
      2. progress:  unsatisfied goal closure increased by >= 0.15 above initial closure and crosses threshold.
      3. pre_grasp: rollout attempted grasping (ever_held or n_close > 0), stable mark within pre_grasp_eef_m.
    """
    if result.get("verdict") in SKIP_VERDICTS:
        return None
    if bool((result.get("diagnostics") or {}).get("host_final_success")):
        return None
    if not rows or len(rows) < 2:
        return None
    ep_dir = Path(episode_dir)
    f0 = rows[0].get("f") or {}
    sat0 = int(round(float(f0.get("n_sat") or 0.0)))
    n_goals = max(1, int(round(float(f0.get("n_goals") or 1.0))))
    init_closure = _unsatisfied_max_closure(rows[0])

    # Tier 1: Subgoal completion frontier (e.g. Long 0/2 -> 1/2, or 1/3 -> 2/3)
    best_subgoal: tuple[int, int, dict[str, Any], Path] | None = None
    for row in rows:
        if not _is_stable_frontier_row(row, spec):
            continue
        f = row.get("f") or {}
        sat = int(round(float(f.get("n_sat") or 0.0)))
        if not (sat0 < sat < n_goals):
            continue
        req = int(row["request_index"])
        path = _mark_state_path(ep_dir, req)
        if path is None:
            continue
        # Maximize n_sat, then prefer earliest request_index at that peak n_sat.
        if best_subgoal is None or sat > best_subgoal[0] or (sat == best_subgoal[0] and req < best_subgoal[1]):
            best_subgoal = (sat, req, row, path)
    if best_subgoal is not None:
        sat, req, row, path = best_subgoal
        return {
            "tier": "subgoal",
            "request_index": req,
            "src_state_path": str(path),
            "score": float(sat) / float(n_goals),
            "n_sat": sat,
            "n_goals": n_goals,
            "closure": _unsatisfied_max_closure(row),
            "suite": str(result["suite"]),
            "task_id": int(result["task_id"]),
            "seed": int(result["seed"]),
            "parent_sid": str(result.get("sid") or ""),
            "trajectory_id": str(result.get("trajectory_id") or f"fresh:{result['suite']}:{result['task_id']}:{result['seed']}"),
        }

    # Tier 2: Significant physical/joint progress frontier (covers Goal 0/1 and Long 0/2)
    if allow_non_subgoal and spec.get("allow_progress", True):
        best_prog: tuple[float, int, dict[str, Any], Path] | None = None
        for row in rows:
            if not _is_stable_frontier_row(row, spec):
                continue
            f = row.get("f") or {}
            closure = _unsatisfied_max_closure(row)
            is_joint = bool(f.get("active_is_joint"))
            thresh = float(spec["min_joint_closure"] if is_joint else spec["min_closure"])
            if closure < thresh or (closure - init_closure) < 0.15:
                continue
            req = int(row["request_index"])
            path = _mark_state_path(ep_dir, req)
            if path is None:
                continue
            if best_prog is None or closure > best_prog[0] or (closure == best_prog[0] and req < best_prog[1]):
                best_prog = (closure, req, row, path)
        if best_prog is not None:
            closure, req, row, path = best_prog
            return {
                "tier": "progress",
                "request_index": req,
                "src_state_path": str(path),
                "score": round(closure, 4),
                "n_sat": int(round(float((row.get("f") or {}).get("n_sat") or 0.0))),
                "n_goals": n_goals,
                "closure": closure,
                "suite": str(result["suite"]),
                "task_id": int(result["task_id"]),
                "seed": int(result["seed"]),
                "parent_sid": str(result.get("sid") or ""),
                "trajectory_id": str(result.get("trajectory_id") or f"fresh:{result['suite']}:{result['task_id']}:{result['seed']}"),
            }

    # Tier 3: Pre-grasp frontier when the rollout actually attempted grasping and failed
    if allow_non_subgoal and spec.get("allow_pre_grasp", True):
        attempted_grasp = any(
            bool((r.get("f") or {}).get("ever_held")) or int((r.get("f") or {}).get("n_close") or 0) > 0
            for r in rows
        )
        if attempted_grasp:
            best_pg: tuple[float, int, dict[str, Any], Path] | None = None
            max_dist = float(spec["pre_grasp_eef_m"])
            for row in rows:
                if not _is_stable_frontier_row(row, spec):
                    continue
                f = row.get("f") or {}
                dist = float(f.get("eef_tgt_dist", -1.0))
                if not (0.0 <= dist <= max_dist):
                    continue
                req = int(row["request_index"])
                path = _mark_state_path(ep_dir, req)
                if path is None:
                    continue
                # Closest stable pre-grasp approach; tie-break earliest request.
                if best_pg is None or dist < best_pg[0] or (dist == best_pg[0] and req < best_pg[1]):
                    best_pg = (dist, req, row, path)
            if best_pg is not None:
                dist, req, row, path = best_pg
                return {
                    "tier": "pre_grasp",
                    "request_index": req,
                    "src_state_path": str(path),
                    "score": round(max(0.0, 1.0 - dist / max(max_dist, 1e-6)), 4),
                    "n_sat": int(round(float((row.get("f") or {}).get("n_sat") or 0.0))),
                    "n_goals": n_goals,
                    "closure": _unsatisfied_max_closure(row),
                    "suite": str(result["suite"]),
                    "task_id": int(result["task_id"]),
                    "seed": int(result["seed"]),
                    "parent_sid": str(result.get("sid") or ""),
                    "trajectory_id": str(result.get("trajectory_id") or f"fresh:{result['suite']}:{result['task_id']}:{result['seed']}"),
                }
    return None


def _copy_state_atomic(src: Path, dst: Path) -> str:
    raw = src.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return digest


class FrontierPool:
    """Self-generated counterfactual frontier buffer + difficulty-adaptive sampler."""

    def __init__(self, state_dir: str | Path, spec: Mapping[str, Any], *, seed: int = 17):
        self.state_dir = Path(state_dir)
        self.spec = resolve_frontier_spec(spec)
        self.seed = int(seed)
        self.rng = random.Random(self.seed + 9973)
        self.task_ema: dict[str, float] = {}
        self.task_fresh_seen: dict[str, int] = {}
        self.forks: dict[str, dict[str, Any]] = {}
        self.seen_parents: set[str] = set()
        self.fork_credit: float = 0.0
        self.next_seq: int = 0
        self.stats_total: dict[str, int] = defaultdict(int)

    @staticmethod
    def task_key(suite: str, task_id: int) -> str:
        return f"{suite}:{int(task_id)}"

    def task_weight(self, suite: str, task_id: int) -> float:
        ema = self.task_ema.get(self.task_key(suite, task_id), 0.5)
        ema = max(0.0, min(1.0, float(ema)))
        w = (1.0 - ema) ** self.spec["difficulty_alpha"]
        return max(self.spec["min_task_weight"], w)

    def _active_fork_ids(self) -> list[str]:
        return [fid for fid, item in self.forks.items() if Path(item["state_file"]).is_file()]

    def _draw_fresh_one(self, curriculum) -> dict[str, Any]:
        alpha = self.spec["difficulty_alpha"]
        if alpha <= 0.0 or len(self.task_ema) < 2:
            return curriculum.next_batch(1)[0]
        max_w = max((self.task_weight(*k.split(":")) for k in self.task_ema), default=1.0)
        max_w = max(max_w, self.spec["min_task_weight"], 1e-6)
        best_entry = None
        best_w = -1.0
        for _ in range(int(self.spec["max_fresh_reject_tries"])):
            entry = curriculum.next_batch(1)[0]
            w = self.task_weight(entry["suite"], int(entry["task_id"]))
            if w > best_w:
                best_w = w
                best_entry = entry
            if self.rng.random() <= min(1.0, w / max_w):
                return entry
        return best_entry if best_entry is not None else curriculum.next_batch(1)[0]

    def _fork_draw_weight(self, item: Mapping[str, Any]) -> float:
        tw = self.task_weight(item["suite"], int(item["task_id"]))
        tier_w = TIER_PRIORITY.get(str(item.get("tier")), 1.0)
        novelty = 1.0 / (1.0 + 0.5 * int(item.get("draws") or 0))
        fail_bonus = 1.25 if item.get("all_fail_parent") else 1.0
        return max(1e-6, tw * tier_w * novelty * fail_bonus)

    def _entry_from_fork(self, item: Mapping[str, Any], curriculum) -> dict[str, Any]:
        horizon = self.spec["frontier_horizon"]
        if horizon is None:
            horizon = getattr(curriculum, "budget", None) or getattr(curriculum, "fresh_horizon", 60)
        entry: dict[str, Any] = {
            "start_id": f"fork:{item['fork_id']}",
            "trajectory_id": item["trajectory_id"],
            "suite": item["suite"],
            "task_id": int(item["task_id"]),
            "seed": int(item["seed"]),
            "K": 0,
            "remaining": None,
            "source_dir": None,
            "source_responses": None,
            "expected": None,
            "teacher_delta": None,
            "horizon": int(horizon),
            "post_calibration_state_file": item["state_file"],
            "post_calibration_state_sha256": item["state_sha256"],
            "frontier_fork_id": item["fork_id"],
            "frontier_tier": item["tier"],
            "frontier_parent_sid": item["parent_sid"],
            "frontier_parent_req": int(item["parent_req"]),
        }
        if getattr(curriculum, "reward_mode", None):
            entry["reward_mode"] = curriculum.reward_mode
        if getattr(curriculum, "train_all_on_success", False):
            entry["train_all_on_success"] = True
        return entry

    def draw_starts(self, n: int, curriculum) -> list[dict[str, Any]]:
        """Draw n start entries (each expanded to G rollouts by StreamPool): mix of fresh K=0 and frontier forks."""
        n = int(n)
        if n <= 0:
            return []
        active = self._active_fork_ids()
        want_forks = 0
        if len(active) >= int(self.spec["min_pool_size"]) and self.spec["fork_fraction"] > 0.0:
            self.fork_credit += n * self.spec["fork_fraction"]
            want_forks = min(int(self.fork_credit), n, len(active))
            self.fork_credit -= want_forks
        n_fresh = n - want_forks
        entries: list[dict[str, Any]] = [self._draw_fresh_one(curriculum) for _ in range(n_fresh)]
        self.stats_total["fresh_drawn"] += n_fresh

        if want_forks > 0:
            pool_ids = list(active)
            chosen: list[str] = []
            for _ in range(want_forks):
                if not pool_ids:
                    break
                weights = [self._fork_draw_weight(self.forks[fid]) for fid in pool_ids]
                pick = self.rng.choices(pool_ids, weights=weights, k=1)[0]
                pool_ids.remove(pick)
                chosen.append(pick)
            for fid in chosen:
                item = self.forks[fid]
                item["draws"] = int(item.get("draws") or 0) + 1
                entries.append(self._entry_from_fork(item, curriculum))
            self.stats_total["forks_drawn"] += len(chosen)
            # Fill any shortfall with fresh starts
            while len(entries) < n:
                entries.append(self._draw_fresh_one(curriculum))
                self.stats_total["fresh_drawn"] += 1
        return entries

    def _evict_lowest_priority(self, task_key: str | None = None) -> None:
        candidates = [
            (fid, item) for fid, item in self.forks.items()
            if task_key is None or self.task_key(item["suite"], item["task_id"]) == task_key
        ]
        if not candidates:
            return
        # Drop lowest tier first, then most drawn, then oldest.
        victim_id, _ = min(
            candidates,
            key=lambda kv: (
                TIER_PRIORITY.get(str(kv[1].get("tier")), 1.0),
                -int(kv[1].get("draws") or 0),
                int(kv[1].get("created_step") or 0),
                kv[0],
            ),
        )
        self.forks.pop(victim_id, None)

    def _add_candidate(self, cand: Mapping[str, Any], *, step: int, all_fail_parent: bool) -> bool:
        dedup_key = f"{cand['parent_sid']}:r{cand['request_index']}"
        if dedup_key in self.seen_parents:
            return False
        tkey = self.task_key(cand["suite"], int(cand["task_id"]))
        src = Path(cand["src_state_path"])
        if not src.is_file():
            return False
        self.next_seq += 1
        fork_id = f"f{step:04d}_{self.next_seq:05d}_{cand['tier'][:3]}"
        dst = self.state_dir / f"{fork_id}.npy"
        try:
            digest = _copy_state_atomic(src, dst)
        except OSError:
            return False
        self.seen_parents.add(dedup_key)
        task_items = [fid for fid, it in self.forks.items() if self.task_key(it["suite"], it["task_id"]) == tkey]
        while len(task_items) >= int(self.spec["max_per_task"]):
            self._evict_lowest_priority(task_key=tkey)
            task_items = [fid for fid, it in self.forks.items() if self.task_key(it["suite"], it["task_id"]) == tkey]
        while len(self.forks) >= int(self.spec["max_pool_size"]):
            self._evict_lowest_priority(task_key=None)
        self.forks[fork_id] = {
            "fork_id": fork_id,
            "suite": str(cand["suite"]),
            "task_id": int(cand["task_id"]),
            "seed": int(cand["seed"]),
            "trajectory_id": str(cand["trajectory_id"]),
            "tier": str(cand["tier"]),
            "score": float(cand["score"]),
            "n_sat": int(cand["n_sat"]),
            "n_goals": int(cand["n_goals"]),
            "closure": float(cand["closure"]),
            "parent_sid": str(cand["parent_sid"]),
            "parent_req": int(cand["request_index"]),
            "state_file": str(dst.resolve()),
            "state_sha256": digest,
            "created_step": int(step),
            "trials": 0,
            "successes": 0,
            "draws": 0,
            "all_fail_parent": bool(all_fail_parent),
        }
        self.stats_total[f"added_{cand['tier']}"] += 1
        return True

    def observe_batch(
        self,
        entries: list[dict[str, Any]],
        results: list[dict[str, Any]],
        *,
        step: int,
        rows_by_dir: Mapping[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Update task EMAs, retire/evict evaluated forks, and extract new frontiers from failed episodes."""
        fresh_n = fresh_ok = fork_n = fork_ok = 0
        retired_mastered = evicted_dead = evicted_stale = 0
        added_by_tier: dict[str, int] = defaultdict(int)
        group_successes: dict[Any, int] = defaultdict(int)

        if len(entries) == len(results):
            pairs = list(zip(entries, results))
        else:
            pairs = [
                (entries[int(res["group"])] if isinstance(res.get("group"), int) and 0 <= int(res["group"]) < len(entries) else {}, res)
                for res in results
            ]

        for entry, res in pairs:
            if res.get("verdict") in SKIP_VERDICTS:
                continue
            ok = bool((res.get("diagnostics") or {}).get("host_final_success"))
            gkey = res["start_group"] if "start_group" in res else res.get("group")
            if gkey is not None:
                group_successes[gkey] += int(ok)
            fid = entry.get("frontier_fork_id") or res.get("frontier_fork_id")
            if fid is None:
                fresh_n += 1
                fresh_ok += int(ok)
                tkey = self.task_key(res["suite"], int(res["task_id"]))
                prev = self.task_ema.get(tkey, 0.5)
                alpha = self.spec["ema_alpha"]
                self.task_ema[tkey] = (1.0 - alpha) * prev + alpha * float(ok)
                self.task_fresh_seen[tkey] = self.task_fresh_seen.get(tkey, 0) + 1
            else:
                fork_n += 1
                fork_ok += int(ok)
                item = self.forks.get(str(fid))
                if item is not None:
                    item["trials"] = int(item.get("trials") or 0) + 1
                    item["successes"] = int(item.get("successes") or 0) + int(ok)

        # Retire mastered or evict dead/stale forks after updating batch outcomes
        for fid in list(self.forks):
            item = self.forks[fid]
            trials = int(item.get("trials") or 0)
            succ = int(item.get("successes") or 0)
            if trials >= int(self.spec["retire_min_trials"]) and (succ / trials) >= self.spec["retire_success_rate"]:
                self.forks.pop(fid, None)
                retired_mastered += 1
                self.stats_total["retired_mastered"] += 1
            elif trials >= int(self.spec["evict_zero_trials"]) and succ == 0:
                self.forks.pop(fid, None)
                evicted_dead += 1
                self.stats_total["evicted_dead"] += 1
            elif trials >= int(self.spec["max_fork_trials"]):
                self.forks.pop(fid, None)
                evicted_stale += 1
                self.stats_total["evicted_stale"] += 1

        # Extract new frontier candidates from failed episodes
        for entry, res in pairs:
            if res.get("verdict") in SKIP_VERDICTS:
                continue
            if bool((res.get("diagnostics") or {}).get("host_final_success")):
                continue
            ep_dir = res.get("episode_dir")
            if not ep_dir:
                continue
            tkey = self.task_key(res["suite"], int(res["task_id"]))
            if self.task_fresh_seen.get(tkey, 0) >= 4 and self.task_ema.get(tkey, 0.5) >= self.spec["extract_max_task_sr"]:
                continue
            gkey = res["start_group"] if "start_group" in res else res.get("group")
            all_fail_group = (gkey is not None and group_successes.get(gkey, 0) == 0)
            if self.spec["all_fail_groups_only"] and not all_fail_group:
                continue
            rows: list[dict[str, Any]] | None = None
            if rows_by_dir is not None and str(ep_dir) in rows_by_dir:
                rows = rows_by_dir[str(ep_dir)]
            else:
                try:
                    from physics_critic import ROWS_CACHE, _ROWS_LOCK, episode_live_rows
                    with _ROWS_LOCK:
                        rows = ROWS_CACHE.get(str(ep_dir))
                    if rows is None:
                        rows = episode_live_rows(ep_dir)
                except Exception:
                    rows = None
            if not rows:
                continue
            is_fork_parent = bool(entry.get("frontier_fork_id") or res.get("frontier_fork_id"))
            allow_non_subgoal = (not is_fork_parent) or bool(self.spec.get("allow_fork_of_fork_non_subgoal", False))
            cand = extract_frontier_candidate(ep_dir, rows, res, self.spec, allow_non_subgoal=allow_non_subgoal)
            if cand is not None and self._add_candidate(cand, step=step, all_fail_parent=all_fail_group):
                added_by_tier[cand["tier"]] += 1

        tier_counts = defaultdict(int)
        suite_counts = defaultdict(int)
        for item in self.forks.values():
            tier_counts[item["tier"]] += 1
            suite_counts[item["suite"]] += 1
        return {
            "frontier/pool_size": len(self.forks),
            "frontier/pool_subgoal": tier_counts["subgoal"],
            "frontier/pool_progress": tier_counts["progress"],
            "frontier/pool_pre_grasp": tier_counts["pre_grasp"],
            "frontier/batch_fresh_n": fresh_n,
            "frontier/batch_fork_n": fork_n,
            "frontier/batch_fresh_sr": (fresh_ok / fresh_n) if fresh_n else None,
            "frontier/batch_fork_sr": (fork_ok / fork_n) if fork_n else None,
            "frontier/added_subgoal": added_by_tier["subgoal"],
            "frontier/added_progress": added_by_tier["progress"],
            "frontier/added_pre_grasp": added_by_tier["pre_grasp"],
            "frontier/retired_mastered": retired_mastered,
            "frontier/evicted_dead": evicted_dead,
            "frontier/evicted_stale": evicted_stale,
            "frontier/pool_long": suite_counts["libero_10"],
            "frontier/pool_goal": suite_counts["libero_goal"],
            "frontier/tracked_tasks": len(self.task_ema),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "spec": dict(self.spec),
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
            "task_ema": dict(self.task_ema),
            "task_fresh_seen": dict(self.task_fresh_seen),
            "forks": {fid: dict(item) for fid, item in self.forks.items()},
            "seen_parents": sorted(self.seen_parents),
            "fork_credit": self.fork_credit,
            "next_seq": self.next_seq,
            "stats_total": dict(self.stats_total),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not state:
            return
        if state.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported frontier_pool schema: {state.get('schema_version')!r}")
        if state.get("rng_state") is not None:
            raw_rng = state["rng_state"]
            # Handle JSON/torch tuple serialization cleanly
            self.rng.setstate((raw_rng[0], tuple(raw_rng[1]), raw_rng[2]))
        self.task_ema = {str(k): float(v) for k, v in (state.get("task_ema") or {}).items()}
        self.task_fresh_seen = {str(k): int(v) for k, v in (state.get("task_fresh_seen") or {}).items()}
        allowed_tiers = {"subgoal"}
        if self.spec.get("allow_progress", True):
            allowed_tiers.add("progress")
        if self.spec.get("allow_pre_grasp", True):
            allowed_tiers.add("pre_grasp")
        restored_forks: dict[str, dict[str, Any]] = {}
        for fid, item in (state.get("forks") or {}).items():
            if not Path(item["state_file"]).is_file():
                continue
            if str(item.get("tier") or "") not in allowed_tiers:
                continue
            trials = int(item.get("trials") or 0)
            succ = int(item.get("successes") or 0)
            if trials >= int(self.spec["retire_min_trials"]) and (succ / trials) >= self.spec["retire_success_rate"]:
                continue
            if trials >= int(self.spec["evict_zero_trials"]) and succ == 0:
                continue
            if trials >= int(self.spec["max_fork_trials"]):
                continue
            restored_forks[str(fid)] = dict(item)
        self.forks = restored_forks
        self.seen_parents = set(str(x) for x in (state.get("seen_parents") or ()))
        self.fork_credit = max(0.0, min(1.0, float(state.get("fork_credit") or 0.0)))
        self.next_seq = int(state.get("next_seq") or 0)
        self.stats_total = defaultdict(int, {str(k): int(v) for k, v in (state.get("stats_total") or {}).items()})


__all__ = [
    "DEFAULT_FRONTIER_SPEC",
    "FrontierPool",
    "SCHEMA_VERSION",
    "TIER_PRIORITY",
    "extract_frontier_candidate",
    "frontier_spec_error",
    "resolve_frontier_spec",
]
