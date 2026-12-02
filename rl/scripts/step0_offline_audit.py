#!/usr/bin/env python3
"""Step 0 Offline Audit & Algorithm Preparation for PA-GiGPO v2 (Phase 1 Pure RL Credit Assignment).

Executes Tasks 0.1 through 0.7 strictly offline on archived Wave-1 trajectories (Arm A, Arm B3, Arm B1),
with zero online rollouts, zero policy weight updates, and strict GPU 0-3 / read-only hardware isolation.

Outputs under <out_dir>/ (default: <nfs_workspace>/runs/phase1_step0_audit):
  - 01_anchor_causality_audit.md  (+ 01_perc_called_audit.md)
  - 02_finish_credit_diagnosis.md (+ 02_solved_requests_table.jsonl, 02_solved_requests_table.csv)
  - 03_anchor_aggregation_comparison.md
  - 04_anchor_quality_analysis.md (+ 04_anchor_quality_and_cross_action.md)
  - 05_macro_micro_gae_mc_analysis.md (+ 05_utility_compatibility_and_macro_micro.md)
  - 06_gradient_stability_analysis.md (+ 06_stability_and_gradient_diagnostics.md)
  - 07_subaction_trace_audit.md   (+ 07_kinematic_subaction_trace_audit.md)
  - summary.json
  - manifest.json
  - proposed_config_c1.json       (non-frozen draft; Step 1 remains LOCKED)
  - proposed_config_b2.json       (non-frozen draft; Step 1 remains LOCKED)
  - git_diff.patch
"""
from __future__ import annotations

import argparse
import bisect
import copy
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RL_DIR = REPO_ROOT / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import critic_cotrain as CC  # noqa: E402
import critic_features as CF  # noqa: E402
import fresh_run as FR  # noqa: E402
import gigpo_credit as GC  # noqa: E402
import physics_critic as PC  # noqa: E402
from scripts.phase1_pair import check_pair  # noqa: E402
import torch  # noqa: E402


ALLOWED_GPUS = {0, 1, 2, 3}
# --------------------------------------------------------------------------- math / stats helpers
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _std(xs: list[float], ddof: int = 0) -> float:
    n = len(xs)
    if n == 0 or n <= ddof:
        return 0.0 if n == 1 and ddof == 0 else float("nan")
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - ddof))


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _dist_summary(xs: list[float]) -> dict[str, Any]:
    clean = [float(x) for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "p5": None, "p25": None,
                "median": None, "p75": None, "p90": None, "p95": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(_mean(clean), 6),
        "std": round(_std(clean), 6),
        "min": round(min(clean), 6),
        "p5": round(_quantile(clean, 0.05), 6),
        "p25": round(_quantile(clean, 0.25), 6),
        "median": round(_quantile(clean, 0.50), 6),
        "p75": round(_quantile(clean, 0.75), 6),
        "p90": round(_quantile(clean, 0.90), 6),
        "p95": round(_quantile(clean, 0.95), 6),
        "max": round(max(clean), 6),
    }


def _mmp90(xs: list[float]) -> dict[str, Any]:
    clean = [float(x) for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {
        "n": len(clean),
        "mean": round(_mean(clean), 6),
        "median": round(_quantile(clean, 0.50), 6),
        "p90": round(_quantile(clean, 0.90), 6),
    }


def _ranks(xs: list[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda idx: xs[idx])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg_rank
        i = j + 1
    return out


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = _mean(xs), _mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-18 or vy <= 1e-18:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return float(cov / math.sqrt(vx * vy))


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    if max(xs) - min(xs) <= 1e-15 or max(ys) - min(ys) <= 1e-15:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "N/A"
        return f"{v:.{digits}f}"
    return str(v)


def _sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(chunk_bytes)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _model_identity_sha256(model_dir: Path) -> dict[str, Any]:
    idx = model_dir / "model.safetensors.index.json"
    cfg = model_dir / "config.json"
    shards = sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())
    if not shards:
        raise AuditDataError(f"no base model weights found in {model_dir}")
    if idx.exists():
        required = set(json.loads(idx.read_text())["weight_map"].values())
        missing = required - {p.name for p in shards}
        if missing:
            raise AuditDataError(f"{model_dir}: missing base model shards {sorted(missing)}")
    shard_meta = [{"name": p.name, "size_bytes": p.stat().st_size, "sha256": _sha256_file(p)} for p in shards]
    combined = hashlib.sha256(json.dumps(shard_meta, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "exists": True,
        "path": str(model_dir),
        "config_sha256": _sha256_file(cfg),
        "index_sha256": _sha256_file(idx),
        "shards": shard_meta,
        "combined_shards_sha256": combined,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_md_with_alias(out_dir: Path, primary_name: str, alias_name: str | None,
                         title: str, abstract: str, keywords: list[str], body: str) -> list[str]:
    today = dt.date.today().isoformat()
    header = (
        "---\n"
        f'title: "{title}"\n'
        f'abstract: "{abstract}"\n'
        f"date: {today}\n"
        f"keywords: {json.dumps(keywords, ensure_ascii=False)}\n"
        'status: "active"\n'
        "---\n\n"
    )
    content = header + body.rstrip() + "\n"
    p_main = out_dir / primary_name
    p_main.write_text(content, encoding="utf-8")
    written = [primary_name]
    if alias_name and alias_name != primary_name:
        (out_dir / alias_name).write_text(content, encoding="utf-8")
        written.append(alias_name)
    return written


# --------------------------------------------------------------------------- workspace & run discovery
class AuditDataError(RuntimeError):
    pass


def _candidate_run_dirs(run_spec: str, roots: list[Path]) -> list[Path]:
    requested = Path(run_spec)
    candidates = [requested.resolve()] if requested.is_dir() else []
    for root in roots:
        candidates.extend(root / parent / requested.name for parent in ("runs", "archive/runs", "archive", "."))
    return list(dict.fromkeys(candidates))


def _build_episode_index(run_dirs: list[Path], roots: list[Path], run_name: str) -> dict[str, Path]:
    """Index episode directory basename -> actual Path across local and NFS locations."""
    idx: dict[str, Path] = {}
    search_parents: list[Path] = []
    for rd in run_dirs:
        if rd.is_dir():
            search_parents.append(rd)
            search_parents.extend(sorted(rd.glob("episodes*")))
    for root in roots:
        for sub in (
            root / "runs" / run_name,
            root / "local" / run_name,
            root / "archive" / run_name,
            root / "archive" / "runs" / run_name,
        ):
            if sub.is_dir():
                search_parents.append(sub)
                search_parents.extend(sorted(sub.glob("episodes*")))
    for parent in dict.fromkeys(search_parents):
        # env_server stores episodes in <episodes-root>/step-<submit-step>/<episode>/.
        for pattern in ("*/hidden_request_marks.jsonl", "step-*/*/hidden_request_marks.jsonl"):
            for mark in parent.glob(pattern):
                idx.setdefault(mark.parent.name, mark.parent)
    return idx


def _resolve_ep_dir(raw_ep: str | None, ep_index: dict[str, Path]) -> Path | None:
    if not raw_ep:
        return None
    p = Path(raw_ep)
    if (p / "hidden_request_marks.jsonl").is_file():
        return p
    if p.name in ep_index:
        return ep_index[p.name]
    return None


def _record_index(directories: list[Path]) -> dict[str, Path]:
    """Index the archived per-session files by rollout ID."""
    index = {}
    for directory in dict.fromkeys(directories):
        for pattern in ("*.json.gz", "*.json"):
            for path in directory.rglob(pattern):
                index.setdefault(path.name.removesuffix(".gz").removesuffix(".json"), path)
    return index


def _completion_lengths(raw_path, sample_path) -> dict[str, int]:
    if not raw_path and not sample_path:
        return {}
    path = Path(raw_path or sample_path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        requests = json.load(stream)["requests"]
    if raw_path:
        return {q["response_id"]: len(q["token_ids"]) for q in requests
                if q.get("response_id") and q.get("token_ids") is not None}
    # env_server records completion_len for all completed requests with
    # measured tokens, including valid requests not sampled for training.
    return {q["response_id"]: q["completion_len"] for q in requests
            if q.get("response_id") and q.get("completion_len") is not None}


def _archived_locations(original: Path, workspace: Path, roots: list[Path]) -> list[Path]:
    locations = [original]
    if original.is_relative_to(workspace):
        relative = original.relative_to(workspace)
        locations.extend(root / relative for root in roots)
    return list(dict.fromkeys(locations))


def _load_run_bundle(label: str, run_spec: str, roots: list[Path], max_step: int) -> dict[str, Any]:
    cands = _candidate_run_dirs(run_spec, roots)
    existing = [c for c in cands if c.is_dir()]
    if not existing:
        raise AuditDataError(f"[{label}] run directory not found; searched: {[str(c) for c in cands]}")

    rollouts_file = next((c / "rollouts.jsonl" for c in existing if (c / "rollouts.jsonl").is_file()), None)
    if rollouts_file is None:
        raise AuditDataError(f"[{label}] rollouts.jsonl missing across {[str(c) for c in existing]}")

    metrics_file = next((c / "metrics.jsonl" for c in existing if (c / "metrics.jsonl").is_file()), None)
    manifest_file = next((c / "manifest.json" for c in existing if (c / "manifest.json").is_file()), None)
    run_name = Path(run_spec).name
    if manifest_file is None or metrics_file is None:
        raise AuditDataError(f"{label}: expected manifest.json and metrics.jsonl beside the archived run")
    manifest = json.loads(manifest_file.read_text())
    cfg = manifest["config"]
    all_rollouts = _read_jsonl(rollouts_file)
    steps_present = sorted({r["step"] for r in all_rollouts})
    extra_steps = [step for step in steps_present if step > max_step]
    rollouts = [r for r in all_rollouts if 1 <= r["step"] <= max_step]
    keys = {(r["step"], r["sid"]) for r in rollouts}
    if len(keys) != len(rollouts):
        raise AuditDataError(f"{label}: repeated rollout IDs in {rollouts_file}; use the reconciled archive")
    counts = Counter(r["step"] for r in rollouts)
    expected = cfg["prompts_per_step"] * cfg["num_generations"]
    for step in range(1, max_step + 1):
        if counts[step] != expected:
            raise AuditDataError(f"{label} step {step}: expected {expected} rollout rows, found {counts[step]}")
    group_size = cfg["stream_group_size"]
    if group_size != 4:
        raise AuditDataError(f"{label}: Step 0 needs the Wave 1 four-rollout start groups, found {group_size}")
    groups = defaultdict(list)
    for row in rollouts:
        groups[(row["step"], row["start_group"])].append((row["suite"], row["task_id"], row["seed"], row["start_id"]))
    for key, starts in groups.items():
        if len(starts) != group_size or len(set(starts)) != 1:
            raise AuditDataError(f"{label} step/group {key}: expected four trajectories of the same start")
    ep_index = _build_episode_index(existing, roots, run_name)
    raw_dirs = []
    for node in cfg["rollout_nodes"]:
        # env_server's --raw-record-dir takes the per-node override, including an explicit null.
        directory = cfg["nodes"][node].get("raw_record_dir", cfg["raw_record_dir"])
        if directory:
            raw_dirs.extend(_archived_locations(Path(directory), Path(cfg["workspace"]), roots))
    raw_dirs.extend(rd / "raw" for rd in existing)
    for root in roots:
        raw_dirs.extend((root / "local" / run_name / "raw", root / "archive" / "local" / run_name / "raw"))
    raw_index = _record_index(raw_dirs)
    sample_index = _record_index([rd / "samples" for rd in existing])
    metrics = _read_jsonl(metrics_file)

    resolved_count = 0
    credit_rows = Counter()
    missing_eps: list[str] = []
    for r in rollouts:
        if r["verdict"] in PC.SKIP_VERDICTS:
            credit_rows["excluded_verdict"] += 1
            r["_credit_eligible"] = False
            r["_resolved_ep_dir"] = None
            continue
        # The trainer receives sample_path only when the episode has trainable tokens.
        # A zero-token episode can still have valid kinematic traces for Task 0.7.
        r["_credit_eligible"] = r["full_completion_tokens"] > 0
        credit_rows["eligible" if r["_credit_eligible"] else "excluded_no_training_tokens"] += 1
        ep_p = _resolve_ep_dir(r.get("episode_dir"), ep_index)
        r["_resolved_ep_dir"] = str(ep_p) if ep_p is not None else None
        if ep_p is not None:
            resolved_count += 1
        elif r["_credit_eligible"]:
            missing_eps.append(f"step={r.get('step')}:sid={r.get('sid')}:{r.get('episode_dir')}")
        sid = str(r.get("sid") or "")
        r["_raw_sample_path"] = str(raw_index[sid]) if sid in raw_index else None
        sample = ep_p / "rollout.json" if ep_p else None
        if sample is None or not sample.is_file():
            sample = sample_index.get(sid)
        r["_training_sample_path"] = str(sample) if sample else None

    if missing_eps:
        raise AuditDataError(f"{label}: missing {len(missing_eps)} scored episodes, first: {missing_eps[0]}")

    ckpts: dict[str, dict[str, Any]] = {}
    for cdir in existing:
        for ck in sorted(cdir.glob("checkpoint-*")):
            suffix = ck.name.removeprefix("checkpoint-")
            ts = ck / "training_state.pt"
            if not suffix.isdigit() or int(suffix) > max_step or not ts.is_file() or ck.name in ckpts:
                continue
            weights = _model_identity_sha256(ck) if any(ck.glob("*.safetensors")) else None
            ckpts[ck.name] = {
                "path": str(ck),
                "training_state_sha256": _sha256_file(ts),
                "trainer_state_sha256": _sha256_file(ck / "trainer_state.json"),
                "model_index_sha256": _sha256_file(ck / "model.safetensors.index.json"),
                "policy_weights": weights,
            }

    required_steps = {0, *range(cfg["save_steps"], max_step + 1, cfg["save_steps"])}
    missing_ckpts = [step for step in sorted(required_steps) if f"checkpoint-{step}" not in ckpts]
    if missing_ckpts:
        raise AuditDataError(f"{label}: missing archived training_state.pt for checkpoints {missing_ckpts}")
    return {
        "label": label,
        "run_name": run_name,
        "primary_dir": str(rollouts_file.parent),
        "all_dirs": [str(c) for c in existing],
        "rollouts_file": str(rollouts_file),
        "rollouts_sha256": _sha256_file(rollouts_file),
        "metrics_file": str(metrics_file) if metrics_file else None,
        "manifest_file": str(manifest_file) if manifest_file else None,
        "manifest": manifest,
        "config": cfg,
        "steps_present_all": steps_present,
        "extra_steps_excluded": extra_steps,
        "rollouts": rollouts,
        "metrics": metrics,
        "resolved_episode_count": resolved_count,
        "credit_episode_counts": {key: credit_rows[key] for key in
                                  ("eligible", "excluded_no_training_tokens", "excluded_verdict")},
        "missing_episodes": missing_eps,
        "raw_sample_count": sum(1 for r in rollouts if r.get("_raw_sample_path")),
        "checkpoints": ckpts,
    }


def _resolve_critic_dir(bundle: dict[str, Any], roots: list[Path]) -> Path:
    original = Path(bundle["config"]["critic_dir"])
    candidates = _archived_locations(original, Path(bundle["config"]["workspace"]), roots)
    candidates.extend(root / "critic" / original.name for root in roots)
    for path in candidates:
        if (path / "feature_spec.json").is_file():
            for name in ("feature_spec.json", *PC.CRITIC_FILES, "cocritic_warm.pt"):
                expected = bundle["manifest"]["source_hashes"].get(str(original / name))
                if expected and _sha256_file(path / name) != expected:
                    raise AuditDataError(f"archived critic hash mismatch for {path / name}")
            return path
    raise AuditDataError(f"critic archive missing: {original}")


def _resolve_base_model(cfg: dict, roots: list[Path]) -> Path:
    original = Path(cfg["base_model"])
    for path in _archived_locations(original, Path(cfg["workspace"]), roots):
        if (path / "config.json").is_file():
            return path
    raise AuditDataError(f"base-model archive missing: {original}")


def _extract_costs_from_config(cfg: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
    references = {}
    if cfg["act_ref"]:
        ref_path = Path(cfg["act_ref"])
        references = json.loads(ref_path.read_text())["ref"]
    costs = {
        "c_act": cfg["act_cost"], "c_fail": cfg["fail_cost"],
        "missed_finish_return": cfg["missed_finish_return"], "exhaust_reward": cfg["exhaust_reward"],
        "ref": references, **(cfg["reward_patch"] or {}),
    }
    if cfg["staged_reward"]:
        costs["staged"] = cfg["staged_reward"]
    return costs, cfg["gae_lambda"], cfg["false_finish_reward"]


# --------------------------------------------------------------------------- pre-step CoCritic replay & episode enrichment
def _finish_events(ep_dir: Path) -> tuple[dict[int, set[str]], int, int]:
    """Join actual host finish events to requests on the shared monotonic episode clock."""
    marks = _read_jsonl(ep_dir / "hidden_request_marks.jsonl")
    times = [mark["t_s"] for mark in marks]
    events = defaultdict(set)
    rejects = unresolved = 0
    for event in _read_jsonl(ep_dir / "finish_attempts.jsonl"):
        verdict = event["verdict"]
        if verdict == "accepted" and event["source"] != "agent":
            continue
        rejects += verdict == "reject"
        # Attempts have 0.1 s precision, marks have 0.001 s. Boundary ties are unassignable.
        t = event["t_s"]
        lo = bisect.bisect_right(times, t - 0.0505) - 1
        hi = bisect.bisect_right(times, t + 0.0505) - 1
        if lo != hi or lo < 0:
            unresolved += 1
            continue
        events[marks[lo]["request_index"]].add(verdict)
    return events, rejects, unresolved


def _load_archived_critic(model, checkpoint: dict, expected_step: int) -> None:
    state = torch.load(Path(checkpoint["path"]) / "training_state.pt", map_location="cpu", weights_only=False)
    if state["global_step"] != expected_step:
        raise AuditDataError(f"{checkpoint['path']}: expected step {expected_step}, found {state['global_step']}")
    model.load_state_dict(state["cocritic"]["state_dict"])


def _credit_trace_ids(episode: Path) -> dict[int, str]:
    """Check the two logs that the training feature reader otherwise treats as empty."""
    requests_path = episode / "driver" / "requests.jsonl"
    requests = _read_jsonl(requests_path)
    if not requests:
        raise AuditDataError(f"missing or empty driver request log for trainable episode: {requests_path}")
    calls_path = episode / "calls.jsonl"
    calls = _read_jsonl(calls_path)
    host_result = episode / "result.json"
    if host_result.is_file():
        result = json.loads(host_result.read_text())
        expected = result["action_requests"] + result["tool_requests"]
        if len(calls) != expected:
            raise AuditDataError(f"{calls_path}: host recorded {expected} calls, archive contains {len(calls)}")
    elif not calls:
        raise AuditDataError(f"{calls_path}: cannot verify zero calls without the host result")
    if any(call["call_index"] != i for i, call in enumerate(calls, 1)):
        raise AuditDataError(f"{calls_path}: public call indices are incomplete or out of order")
    return {row["index"]: str(row["response_id"]) for row in requests
            if type(row["index"]) is int and row.get("response_id") and not row.get("replayed")}


@torch.no_grad()
def _score_bundle_chronological(bundle: dict[str, Any], critic_dir: Path) -> dict[str, Any]:
    """Score with the latest archived critic strictly preceding the round. Never fit a critic."""
    frozen = PC.FrozenCritic(critic_dir)
    cocritic = CC.CoCritic(critic_dir, hidden_dim=2048, use_hidden=False).eval()
    checkpoints = {int(name.split("-")[1]): info for name, info in bundle["checkpoints"].items()}
    checkpoint_steps = sorted(checkpoints)
    latest_step = checkpoint_steps[-1]
    reference_critic = CC.CoCritic(critic_dir, hidden_dim=2048, use_hidden=False).eval()
    _load_archived_critic(reference_critic, checkpoints[latest_step], latest_step)
    loaded_step = None
    cfg = bundle["config"]
    costs, lam, ffr = _extract_costs_from_config(cfg)
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in bundle["rollouts"]:
        by_step[int(r["step"])].append(r)

    scored_steps: dict[int, dict[str, Any]] = {}
    logged_sigma = {row["step"]: row.get("cocritic/sigma") for row in bundle["metrics"]}
    causality_violations = 0
    total_live_requests = 0
    requests_without_response_id = 0
    episodes_without_keyed_advantage = 0
    replay_adv_corrs: list[tuple[float, float]] = []

    snapshot_steps = {}
    unresolved_finish_events = 0
    for step in sorted(by_step):
        snapshot_step = checkpoint_steps[bisect.bisect_left(checkpoint_steps, step) - 1]
        if loaded_step != snapshot_step:
            _load_archived_critic(cocritic, checkpoints[snapshot_step], snapshot_step)
            loaded_step = snapshot_step
        snapshot_steps[step] = snapshot_step
        step_rows = by_step[step]
        ep_records: dict[int, dict[str, Any]] = {}
        group_keys: list[Any] = []
        raw_frozen_advs: list[float] = []

        for idx, r in enumerate(step_rows):
            group_keys.append((step, r["start_group"], r["suite"], r["task_id"], r["seed"]))
            ep_path_str = r.get("_resolved_ep_dir")
            if not r["_credit_eligible"]:
                continue
            ep_dir = Path(ep_path_str)
            rids = _credit_trace_ids(ep_dir)
            all_rows, _ = CF.episode_states(str(ep_dir))
            # Task 0.1 causality verification on full episode rows (including replayed prefix if any)
            cum_perc = 0
            for rr in all_rows:
                expected_flag = float(cum_perc > 0)
                if not rr["replayed"] and rr["f"]["perc_called"] != expected_flag:
                    causality_violations += 1
                cum_perc += int(rr.get("req_perc") or 0)

            rows = sorted((q for q in all_rows if not q["replayed"]), key=lambda q: int(q["request_index"]))
            if not rows:
                raise AuditDataError(f"no live request marks for {ep_dir}")
            total_live_requests += len(rows)
            requests_without_response_id += sum(q["request_index"] not in rids for q in rows)
            task_key = f'{r["suite"]}:{int(r["task_id"])}'
            host_ok = bool(r.get("success"))
            term = str(r.get("termination") or "")
            res_like = {
                "suite": r["suite"],
                "task_id": int(r["task_id"]),
                "verdict": r.get("verdict"),
                "termination": term,
                "diagnostics": {"host_final_success": host_ok, "termination_reason": term},
            }

            # Frozen warm-start critic values & advantages (for sigma0 and stationary reference)
            v_frozen = frozen.score_rows(rows, task_key)
            nv_frozen = frozen.next_values_same_t(rows, task_key) if frozen.same_t is not None else None
            adv_frozen = PC.request_advantages(
                [(int(q["request_index"]), vf) for q, vf in zip(rows, v_frozen)],
                PC.advantage_return(res_like, ffr),
                lam,
                nv_frozen,
            )
            raw_frozen_advs.extend(v for req, v in adv_frozen.items() if req in rids)

            # Pre-step CoCritic values, same-t next values, and V(s_{t+1}, t+1) drift diagnostics
            x = frozen.featurize(rows, task_key)
            v_co = cocritic.values(x).tolist()
            v_reference = reference_critic.values(x).tolist()
            nv_co: list[float | None] | None = None
            if frozen.same_t is not None:
                nr = frozen.next_rows_same_t(rows)
                have = [k for k, q in enumerate(nr) if q is not None]
                nv_co = [None] * len(rows)
                if have:
                    xn = frozen.featurize([nr[k] for k in have], task_key)
                    for k, val in zip(have, cocritic.values(xn).tolist()):
                        nv_co[k] = val

            values_pairs = [(int(q["request_index"]), val) for q, val in zip(rows, v_co)]
            imm = PC.request_costs(rows, costs, task_key)
            ret = PC.staged_return(res_like, rows, task_key, ffr, costs)
            adv_gae = PC.request_advantages(values_pairs, ret, lam, nv_co, imm)
            lengths = _completion_lengths(r["_raw_sample_path"], r["_training_sample_path"])
            events, observed_rejects, unresolved = _finish_events(ep_dir)
            reject_count = r["gate_rejections"]
            if reject_count is not None:
                if observed_rejects > reject_count:
                    raise AuditDataError(f"{ep_dir}: more rejected finish events than the logged episode total")
                unresolved += reject_count - observed_rejects
            unresolved_finish_events += unresolved

            # Same-t drift per step k < T-1: d_k = V(s_{k+1}, k) - V(s_{k+1}, k+1)
            step_drifts = [0.0] * len(rows)
            for k in range(len(rows) - 1):
                if nv_co is not None and nv_co[k] is not None:
                    step_drifts[k] = float(nv_co[k] - v_co[k + 1])
            cum_drift_suffix = [0.0] * len(rows)
            running_drift = 0.0
            for k in range(len(rows) - 1, -1, -1):
                running_drift += step_drifts[k]
                cum_drift_suffix[k] = running_drift

            # Attach rich per-row read-only diagnostic metadata (never touches row["f"]!)
            for k, q in enumerate(rows):
                req_idx = int(q["request_index"])
                is_last = k == len(rows) - 1
                agent_fin = term == "agent_finished"
                observed = events.get(req_idx, set())
                if is_last and agent_fin:
                    fin_type = "accepted_finish" if host_ok else "false_finish"
                elif "reject" in observed:
                    fin_type = "rejected_finish"
                else:
                    fin_type = "none"
                called_fin = fin_type != "none"

                q["_audit"] = {
                    "sid": str(r.get("sid")),
                    "step": step,
                    "suite": r["suite"],
                    "task_id": int(r["task_id"]),
                    "seed": int(r["seed"]),
                    "verdict": str(r.get("verdict") or ""),
                    "termination": term,
                    "host_success": host_ok,
                    "agent_finished": agent_fin,
                    "missed_finish_ep": bool(host_ok and not agent_fin),
                    "finish_type": fin_type,
                    "called_finish": called_fin,
                    "gate_rejections_ep": reject_count,
                    "finish_events_in_request": sorted(observed),
                    "critic_snapshot_step": snapshot_step,
                    "completion_length": lengths.get(rids.get(req_idx)),
                    "v_co": float(v_co[k]),
                    "v_next_same_t": float(nv_co[k]) if (nv_co is not None and nv_co[k] is not None) else None,
                    "v_next_raw": float(v_co[k + 1]) if k + 1 < len(rows) else None,
                    "delta_v_same_t": (
                        float(nv_co[k] - v_co[k])
                        if (nv_co is not None and nv_co[k] is not None)
                        else (float(ret - v_co[k]) if is_last else 0.0)
                    ),
                    "same_t_drift_step": float(step_drifts[k]),
                    "same_t_drift_sum": float(cum_drift_suffix[k]),
                    "v_frozen": float(v_frozen[k]),
                    "v_reference": float(v_reference[k]),
                    "reference_critic_step": latest_step,
                    "imm_cost": float((imm or {}).get(req_idx, 0.0)),
                }

            ep_records[idx] = {
                "rows": rows,
                "task_key": task_key,
                "adv_gae": adv_gae,
                "imm": imm,
                "ret": ret,
                "total_return": ret + sum((imm or {}).values()),
                "host_success": host_ok,
                "agent_finished": (term == "agent_finished"),
                "rids": rids,
                "buf_start": 0,
                "_rollout_row": r,
                "_episode_dir": str(ep_dir),
            }


        sigma0 = _std(raw_frozen_advs) if raw_frozen_advs else 1.0
        if not sigma0 or not math.isfinite(sigma0):
            sigma0 = 1.0
        sigma_used = sigma0 if step == 1 else logged_sigma[step - 1]

        # Compare the archived-weight estimate to the advantage logged by the online run.
        n_reqs_step = sum(len(rec["rows"]) for rec in ep_records.values())
        offset = 0
        for rec in ep_records.values():
            rec["buf_start"] = offset
            offset += len(rec["rows"])
        keyed_live: list[dict[str, float] | None] = [None] * len(step_rows)
        buf_live: dict[str, Any] = {"adv": [0.0] * n_reqs_step}
        gigpo_spec_cfg = cfg.get("gigpo_spec")
        if isinstance(gigpo_spec_cfg, dict):
            ep_copy = {
                i: {**rec, "adv_gae": dict(rec["adv_gae"])}
                for i, rec in ep_records.items()
            }
            GC.apply_gigpo_advantages(keyed_live, buf_live, ep_copy, group_keys, sigma_used, gigpo_spec_cfg)
        else:
            # Official CaPtain / group-relative GAE
            pend = {
                i: (rec["adv_gae"], rec["total_return"], rec["rids"], rec["buf_start"])
                for i, rec in ep_records.items()
            }
            buf_live["adv"] = [a for rec in ep_records.values() for a in rec["adv_gae"].values()]
            for i, rec in ep_records.items():
                keyed_live[i] = {rec["rids"][k]: v / sigma_used for k, v in rec["adv_gae"].items() if k in rec["rids"]}
            CC._group_relative(keyed_live, buf_live, pend, group_keys, sigma_used)

        for i, rec in ep_records.items():
            logged_adv = rec["_rollout_row"].get("advantage")
            if not keyed_live[i]:
                episodes_without_keyed_advantage += 1
            elif isinstance(logged_adv, (int, float)):
                # train.py logs the response-keyed sum before the solved-suffix token mask.
                replay_adv = float(sum(keyed_live[i].values()))
                replay_adv_corrs.append((float(logged_adv), replay_adv))

        scored_steps[step] = {
            "step": step,
            "sigma": sigma_used,
            "group_keys": group_keys,
            "n_slots": len(step_rows),
            "ep_records": ep_records,
        }

    logged_xs = [p[0] for p in replay_adv_corrs]
    replay_ys = [p[1] for p in replay_adv_corrs]
    return {
        "label": bundle["label"],
        "costs": costs,
        "gae_lambda": lam,
        "false_finish_reward": ffr,
        "critic_snapshot_by_round": snapshot_steps,
        "reference_critic_step": latest_step,
        "unresolved_finish_events": unresolved_finish_events,
        "causality_violations": causality_violations,
        "total_live_requests": total_live_requests,
        "requests_without_response_id": requests_without_response_id,
        "episodes_without_keyed_advantage": episodes_without_keyed_advantage,
        "replay_vs_logged_adv_pearson": _pearson(logged_xs, replay_ys),
        "replay_vs_logged_adv_pairs": len(replay_adv_corrs),
        "steps": scored_steps,
    }


def _evaluate_credit_scheme(scored_bundle: dict[str, Any], mode_kind: str, gigpo_spec: dict[str, Any] | None = None,
                            utility_override: str | None = None) -> dict[str, Any]:
    """Evaluate a credit scheme across all steps of a scored bundle (strictly per-step batch & scope='group').

    mode_kind:
      - 'gigpo': runs GC.apply_gigpo_advantages(..., spec=gigpo_spec, audit_out=...)
      - 'official_captain': runs CC._group_relative (Official CaPtain group-relative outcome + episode-centered GAE)
    utility_override (Task 0.5 sensitivity study only, never touches production code):
      - None: standard gigpo_credit
      - 'std_blend': blend independently z-scored GAE and MC within the current round
      - 'residual_mc': U_MC - V_co(s_t, t)
    """
    records_out: list[dict[str, Any]] = []
    step_stats_list: list[dict[str, Any]] = []
    scaled_by_ep_req: dict[tuple[str, int], float] = {}

    ema_sig: float | None = None
    previous_arm = None
    for step in sorted(scored_bundle["steps"]):
        st = scored_bundle["steps"][step]
        arm = step - st["step"]  # pooled view offsets the batch key for each arm
        if arm != previous_arm:
            ema_sig = None
            previous_arm = arm
        gkeys = st["group_keys"]
        ep_in = st["ep_records"]
        if not ep_in:
            continue

        ep_copy: dict[int, dict[str, Any]] = {}
        offset = 0
        gaes, mcs, values = {}, {}, {}
        for i, rec in ep_in.items():
            if utility_override is not None and gigpo_spec is not None:
                gamma = float(gigpo_spec.get("gamma", 0.95))
                umc = GC.discounted_step_returns(rec["rows"], rec["ret"], rec["imm"], gamma)
                for q in rec["rows"]:
                    ri = int(q["request_index"])
                    gaes[i, ri] = float(rec["adv_gae"][ri])
                    mcs[i, ri] = float(umc[ri])
                    values[i, ri] = float(q["_audit"]["v_co"])
            ep_copy[i] = {
                **rec,
                "buf_start": offset,
            }
            offset += len(rec["rows"])
        diagnostic_utility = None
        if utility_override == "residual_mc":
            diagnostic_utility = {k: mc - values[k] for k, mc in mcs.items()}
        elif utility_override == "std_blend":
            mean_gae, mean_mc = _mean(list(gaes.values())), _mean(list(mcs.values()))
            sd_gae, sd_mc = _std(list(gaes.values())), _std(list(mcs.values()))
            blend = float(gigpo_spec.get("mc_blend", 0.5))
            diagnostic_utility = {
                k: (1 - blend) * ((g - mean_gae) / sd_gae if sd_gae > 0 else 0.0)
                + blend * ((mcs[k] - mean_mc) / sd_mc if sd_mc > 0 else 0.0)
                for k, g in gaes.items()
            }

        keyed: list[dict[str, float] | None] = [None] * st["n_slots"]
        buf: dict[str, Any] = {"adv": [0.0] * offset}
        sig_pre = ema_sig if ema_sig is not None else st["sigma"]

        if mode_kind == "gigpo":
            assert gigpo_spec is not None
            step_audit: list[dict[str, Any]] = []
            GC.apply_gigpo_advantages(keyed, buf, ep_copy, gkeys, sig_pre, gigpo_spec,
                                      audit_out=step_audit, audit_utility=diagnostic_utility)
            obs_std = _std(buf["adv"]) if len(buf["adv"]) > 1 else sig_pre
            if obs_std and math.isfinite(obs_std) and obs_std > 0:
                ema_sig = CC.ema_std(sig_pre, obs_std)
            if "gigpo_stats" in buf:
                step_stats_list.append(buf["gigpo_stats"])

            for a in step_audit:
                ep_rec = ep_in[a["ep_idx"]]
                row_obj = ep_rec["rows"][a["pos_in_ep"]]
                aud = row_obj["_audit"]
                # Restore true un-overridden a_gae for reporting
                true_gae = float(ep_rec["adv_gae"][a["request_index"]])
                scaled = float(a["a_final"]) / sig_pre
                scaled_by_ep_req[(aud["sid"], a["request_index"])] = scaled
                records_out.append({
                    **a,
                    "audit_batch_key": step,
                    "a_gae": true_gae,
                    "sigma_step": sig_pre,
                    "a_scaled": scaled,
                    "row": row_obj,
                    "meta": aud,
                    "total_return": ep_rec["total_return"],
                    "ret": ep_rec["ret"],
                })
        else:
            # Official CaPtain group-relative outcome + centered GAE (with optional solved_suffix_credit)
            solved_zero = bool((gigpo_spec or {}).get("solved_suffix_credit", True))
            groups_map: dict[Any, list[int]] = defaultdict(list)
            for i in ep_copy:
                if gkeys[i] is not None:
                    groups_map[gkeys[i]].append(i)
            g_base = {
                i: _mean([ep_copy[m]["total_return"] for m in members])
                for members in groups_map.values() if len(members) >= 2
                for i in members
            }
            raw_adv_list: list[float] = []
            per_ep_vals: dict[int, list[tuple[int, float, float, float]]] = {}
            for i, rec in ep_copy.items():
                adv_d = rec["adv_gae"]
                m_gae = _mean(list(adv_d.values())) if adv_d else 0.0
                ksat = GC.first_stably_solved_pos(rec["rows"], rec["host_success"]) if solved_zero else None
                ep_list = []
                for k, q in enumerate(rec["rows"]):
                    ri = int(q["request_index"])
                    if i in g_base:
                        a_mac = float(rec["total_return"] - g_base[i])
                        a_mic = float(adv_d[ri] - m_gae)
                        a_fin = a_mac + a_mic
                    else:
                        a_mac = float(adv_d[ri])
                        a_mic = 0.0
                        a_fin = a_mac
                    # Official CaPtain env_server solved_suffix_credit=True zeroes task credit on post-all_sat suffix
                    # EXCEPT wait: env_server marks solved_suffix_credit=0 on requests whose pre-request mark is all_sat!
                    in_suf = (ksat is not None) and (k >= ksat)
                    eff_fin = 0.0 if (solved_zero and in_suf) else a_fin
                    raw_adv_list.append(a_fin)
                    ep_list.append((k, a_mac, a_mic, eff_fin))
                per_ep_vals[i] = ep_list
            obs_std = _std(raw_adv_list) if len(raw_adv_list) > 1 else sig_pre
            if obs_std and math.isfinite(obs_std) and obs_std > 0:
                ema_sig = CC.ema_std(sig_pre, obs_std)
            for i, rec in ep_in.items():
                umc = GC.discounted_step_returns(rec["rows"], rec["ret"], rec["imm"], gigpo_spec["gamma"])
                for k, a_mac, a_mic, eff_fin in per_ep_vals[i]:
                    q = rec["rows"][k]
                    ri = int(q["request_index"])
                    aud = q["_audit"]
                    scaled = eff_fin / sig_pre
                    scaled_by_ep_req[(aud["sid"], ri)] = scaled
                    ksat = GC.first_stably_solved_pos(rec["rows"], rec["host_success"])
                    in_suf = (ksat is not None) and (k >= ksat)
                    is_acc = in_suf and bool(rec["agent_finished"]) and (k == len(rec["rows"]) - 1)
                    records_out.append({
                        "audit_batch_key": step,
                        "ep_idx": i,
                        "request_index": ri,
                        "pos_in_ep": k,
                        "n_ep_requests": len(rec["rows"]),
                        "anchor_key": ("ep", i, ri),
                        "anchor_M": 1,
                        "anchor_group_size": 1,
                        "anchor_baseline": 0.0,
                        "is_singleton": True,
                        "u_mc": float(umc[ri]),
                        "a_gae": float(rec["adv_gae"][ri]),
                        "u_step": float(rec["adv_gae"][ri]),
                        "a_step_raw": a_mic,
                        "a_step": 0.0 if solved_zero and in_suf else a_mic,
                        "a_macro": 0.0 if solved_zero and in_suf else a_mac,
                        "a_final": eff_fin,
                        "in_solved_suffix": in_suf,
                        "is_accepted_finish": is_acc,
                        "is_lingering_solved": in_suf and not is_acc,
                        "missed_finish": bool(rec["host_success"] and not rec["agent_finished"]),
                        "has_group": i in g_base,
                        "n_accepted_in_anchor": int(is_acc),
                        "n_lingering_in_anchor": int(in_suf and not is_acc),
                        "sigma_step": sig_pre,
                        "a_scaled": scaled,
                        "row": q,
                        "meta": aud,
                        "total_return": rec["total_return"],
                        "ret": rec["ret"],
                    })

    return {
        "records": records_out,
        "step_stats": step_stats_list,
        "scaled_map": scaled_by_ep_req,
    }


# --------------------------------------------------------------------------- Task 0.1 & Task 0.4: Anchor Quality + Causality
def _audit_bucket(r: dict[str, Any]) -> tuple:
    return (r["audit_batch_key"], r["anchor_key"])


def _request_key(r: dict[str, Any]) -> tuple:
    return (r["audit_batch_key"], r["meta"]["sid"], r["request_index"])


def _records_by_request(records: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    indexed = {_request_key(r): r for r in records}
    if len(indexed) != len(records):
        raise AuditDataError("Repeated request identity in the offline credit comparison")
    return indexed


def _fraction(count: float, total: float) -> float | None:
    return round(count / total, 6) if total else None


def _anchor_heterogeneity_stats(eval_res: dict[str, Any]) -> dict[str, Any]:
    """Compute physical state heterogeneity & cross-action coverage across anchor buckets (strictly scope='group')."""
    by_anchor: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in eval_res["records"]:
        by_anchor[_audit_bucket(r)].append(r)

    n_anchors = len(by_anchor)
    n_reqs = len(eval_res["records"])
    m_counts_anchor = Counter()
    m_counts_req = Counter()
    group_sizes: list[float] = []
    anchor_ms: list[float] = []

    std_v_co: list[float] = []
    std_v_frozen: list[float] = []
    std_v_reference: list[float] = []
    eef_tgt_spread_std: list[float] = []
    eef_tgt_spread_range: list[float] = []
    obj_pose_spread: list[float] = []
    eef_pose_spread: list[float] = []
    phase_consistent_flags: list[float] = []
    held_consistent_flags: list[float] = []
    u_var_list: list[float] = []
    u_std_list: list[float] = []

    multi_m_anchors = 0
    cross_action_coarse_anchors = 0
    cross_action_fine_anchors = 0
    action_type_counts_multi = Counter()
    action_type_utils_centered: dict[str, list[float]] = defaultdict(list)

    # State-category M>=2 coverage (Grasp, Place, Solved/Finish)
    cat_total = Counter()
    cat_m_ge2 = Counter()
    for r in eval_res["records"]:
        ph = r["row"]["phase"]
        rt = r["row"]["req_type"]
        is_m2 = r["anchor_M"] >= 2
        if ph == "pre_grasp" or rt == "grasp_close":
            cat_total["grasp"] += 1
            cat_m_ge2["grasp"] += int(is_m2)
        if ph in ("held_lifted", "transport", "near_goal") or rt == "release_open":
            cat_total["place"] += 1
            cat_m_ge2["place"] += int(is_m2)
        if ph == "solved" or r["meta"]["finish_type"] == "accepted_finish":
            cat_total["finish_or_solved"] += 1
            cat_m_ge2["finish_or_solved"] += int(is_m2)

    for items in by_anchor.values():
        sids = {it["meta"]["sid"] for it in items}
        m_val = len(sids)
        n_val = len(items)
        if m_val > 4 or any(it["anchor_M"] != m_val or it["anchor_group_size"] != n_val for it in items):
            raise AuditDataError("Anchor membership disagrees with the independently counted G=4 requests and rollouts")
        m_counts_anchor[m_val] += 1
        m_counts_req[m_val] += n_val
        group_sizes.append(float(n_val))
        anchor_ms.append(float(m_val))

        if n_val >= 2:
            std_v_co.append(_std([it["meta"]["v_co"] for it in items]))
            std_v_frozen.append(_std([it["meta"]["v_frozen"] for it in items]))
            std_v_reference.append(_std([it["meta"]["v_reference"] for it in items]))

            et_dists = [float(it["row"]["f"]["eef_tgt_dist"]) for it in items if float(it["row"]["f"]["eef_tgt_dist"]) >= 0.0]
            if len(et_dists) >= 2:
                eef_tgt_spread_std.append(_std(et_dists))
                eef_tgt_spread_range.append(max(et_dists) - min(et_dists))

            # Active object 3D pose spread (RMS distance to anchor centroid in metres)
            tps = []
            for it in items:
                gids = it["row"].get("goal_ids") or []
                act = it["row"].get("active_goal")
                gtp = it["row"].get("goal_tp") or []
                if act in gids:
                    gi = gids.index(act)
                    if gi < len(gtp) and isinstance(gtp[gi], list) and len(gtp[gi]) == 3:
                        tps.append([float(x) for x in gtp[gi]])
            if len(tps) >= 2:
                cx, cy, cz = (_mean([p[d] for p in tps]) for d in range(3))
                rms = math.sqrt(_mean([(p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2 for p in tps]))
                obj_pose_spread.append(rms)

            eefs = [it["row"]["eef"] for it in items if isinstance(it["row"].get("eef"), list) and len(it["row"]["eef"]) == 3]
            if len(eefs) >= 2:
                cx, cy, cz = (_mean([p[d] for p in eefs]) for d in range(3))
                eef_pose_spread.append(math.sqrt(_mean([(p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2 for p in eefs])))

            phases = {it["row"]["phase"] for it in items}
            helds = {int(float(it["row"]["f"].get("held", 0.0)) > 0.5) for it in items}
            phase_consistent_flags.append(1.0 if len(phases) == 1 else 0.0)
            held_consistent_flags.append(1.0 if len(helds) == 1 else 0.0)

            us = [float(it["u_step"]) for it in items]
            u_std = _std(us)
            u_std_list.append(u_std)
            u_var_list.append(u_std ** 2)

        if m_val >= 2:
            multi_m_anchors += 1
            coarse_types = set()
            fine_types = set()
            u_mean_b = _mean([float(it["u_step"]) for it in items])
            for it in items:
                rt = it["row"]["req_type"]
                ft = it["meta"]["finish_type"]
                if it["meta"]["called_finish"]:
                    coarse = "termination_finish"
                    fine = ft
                elif it["row"]["req_phys"] > 0:
                    coarse = "physical_action"
                    fine = rt
                elif it["row"]["req_perc"] > 0:
                    coarse = "pure_perception"
                    fine = rt
                elif rt == "observe_query":
                    coarse = "other_query"
                    fine = rt
                else:
                    coarse = "no_call"
                    fine = "no_call"
                coarse_types.add(coarse)
                fine_types.add(fine)
                action_type_counts_multi[coarse] += 1
                action_type_utils_centered[coarse].append(float(it["u_step"]) - u_mean_b)
            if len(coarse_types) >= 2:
                cross_action_coarse_anchors += 1
            if len(fine_types) >= 2:
                cross_action_fine_anchors += 1

    # CaPtain §4.5 pure perception |A| mass share
    pure_perc_abs = 0.0
    total_abs = 0.0
    pure_perc_n = 0
    for r in eval_res["records"]:
        q = r["row"]
        is_pure_perc = (int(q.get("req_perc") or 0) > 0) and (int(q.get("req_phys") or 0) == 0) and (not r["meta"]["called_finish"])
        av = abs(float(r["a_final"]))
        total_abs += av
        if is_pure_perc:
            pure_perc_abs += av
            pure_perc_n += 1

    return {
        "n_requests": n_reqs,
        "n_anchors": n_anchors,
        "active_anchors_n_ge2": sum(1 for x in group_sizes if x >= 2),
        "multi_rollout_anchors_m_ge2": multi_m_anchors,
        "req_singleton_frac_n1": _fraction(sum(1 for r in eval_res["records"] if r["anchor_group_size"] == 1), n_reqs),
        "req_m1_frac": _fraction(m_counts_req[1], n_reqs),
        "anchor_m_counts": {str(k): m_counts_anchor[k] for k in (1, 2, 3, 4)},
        "request_m_counts": {str(k): m_counts_req[k] for k in (1, 2, 3, 4)},
        "cross_rollout_M_stats": _mmp90(anchor_ms),
        "group_size_stats": _mmp90(group_sizes),
        "within_anchor_std_v_cocritic": _mmp90(std_v_co),
        "within_anchor_std_v_frozen": _mmp90(std_v_frozen),
        "within_anchor_std_v_reference": _mmp90(std_v_reference),
        "reference_critic_steps": sorted({r["meta"]["reference_critic_step"] for r in eval_res["records"]}),
        "eef_target_dist_std_m": _mmp90(eef_tgt_spread_std),
        "eef_target_dist_range_m": _mmp90(eef_tgt_spread_range),
        "object_pose_rms_spread_m": _mmp90(obj_pose_spread),
        "eef_pose_rms_spread_m": _mmp90(eef_pose_spread),
        "phase_consistency_rate": _fraction(sum(phase_consistent_flags), len(phase_consistent_flags)),
        "held_substate_consistency_rate": _fraction(sum(held_consistent_flags), len(held_consistent_flags)),
        "within_anchor_utility_std": _mmp90(u_std_list),
        "within_anchor_utility_var": _mmp90(u_var_list),
        "cross_action_coarse_coverage_m_ge2": _fraction(cross_action_coarse_anchors, multi_m_anchors),
        "cross_action_fine_coverage_m_ge2": _fraction(cross_action_fine_anchors, multi_m_anchors),
        "multi_anchor_action_counts": dict(action_type_counts_multi),
        "multi_anchor_centered_utility_by_action": {
            k: _dist_summary(vs) for k, vs in sorted(action_type_utils_centered.items())
        },
        "key_state_m_ge2_coverage": {
            k: {
                "total_requests": cat_total[k],
                "m_ge2_requests": cat_m_ge2[k],
                "m_ge2_rate": _fraction(cat_m_ge2[k], cat_total[k]),
                "m1_rate": _fraction(cat_total[k] - cat_m_ge2[k], cat_total[k]),
            }
            for k in ("grasp", "place", "finish_or_solved")
        },
        "pure_perception_abs_adv_share": _fraction(pure_perc_abs, total_abs),
        "pure_perception_req_share": _fraction(pure_perc_n, n_reqs),
    }


# --------------------------------------------------------------------------- Task 0.2: Accepted Finish Diagnosis
def _analyze_finish_credit(scored_b1: dict[str, Any], eval_v1: dict[str, Any],
                           eval_shrunk_pfalse: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    shrunk_map = _records_by_request(eval_shrunk_pfalse["records"])
    if shrunk_map.keys() != _records_by_request(eval_v1["records"]).keys():
        raise AuditDataError("Finish credit comparison requires identical archived requests")
    peers = defaultdict(list)
    for r in eval_v1["records"]:
        peers[_audit_bucket(r)].append(r)

    req_finish_counts = Counter()
    ep_term_counts = Counter()
    missed_finish_eps = 0
    total_eps = 0
    for st in scored_b1["steps"].values():
        for rec in st["ep_records"].values():
            total_eps += 1
            term = rec["rows"][0]["_audit"]["termination"]
            ep_term_counts[term] += 1
            if rec["host_success"] and not rec["agent_finished"]:
                missed_finish_eps += 1

    solved_rows_export: list[dict[str, Any]] = []
    accepted_all: list[dict[str, Any]] = []
    accepted_neg: list[dict[str, Any]] = []

    # Hypothesis counters for negative accepted_finish in v1
    h_counts = Counter()

    for r in eval_v1["records"]:
        ft = r["meta"]["finish_type"]
        req_finish_counts[ft] += 1
        ph = r["row"]["phase"]
        accepted = ft == "accepted_finish"
        if ph != "solved" and not accepted and not r["is_lingering_solved"]:
            continue

        sh = shrunk_map[_request_key(r)]
        is_last = r["pos_in_ep"] + 1 == r["n_ep_requests"]
        terminal_residual = r["u_mc"] - (r["ret"] + r["meta"]["imm_cost"]) if is_last else None
        rec_row = {
            "request_id": f"{r['meta']['sid']}:r{r['request_index']}",
            "step": r["meta"]["step"],
            "suite_task": f"{r['meta']['suite']}:{r['meta']['task_id']}",
            "phase": ph,
            "request_finish_type": ft,
            "finish_type": ft,
            "episode_termination_type": r["meta"]["termination"],
            "accepted_finish": accepted,
            "credited_as_solved_suffix_finish": r["is_accepted_finish"],
            "lingering_solved": bool(r["is_lingering_solved"]),
            "req_phys": r["row"]["req_phys"],
            "req_phys_bad": r["row"]["req_phys_bad"],
            "imm_cost": r["meta"]["imm_cost"],
            "terminal_mc_minus_ret_plus_cost": terminal_residual,
            "V_t": r["meta"]["v_co"],
            "V_next_same_t": r["meta"]["v_next_same_t"],
            "same_t_drift_sum": r["meta"]["same_t_drift_sum"],
            "U_MC": r["u_mc"],
            "A_GAE": r["a_gae"],
            "U_boot": r["u_step"],
            "A_step": r["a_step"],
            "A_macro": r["a_macro"],
            "A_final": r["a_final"],
            "anchor_baseline": r["anchor_baseline"],
            "anchor_M": int(r["anchor_M"]),
            "anchor_group_size": int(r["anchor_group_size"]),
            "n_accepted_in_anchor": int(r["n_accepted_in_anchor"]),
            "n_lingering_in_anchor": int(r["n_lingering_in_anchor"]),
            "anchor_baseline_shrunk_loro_pfalse": sh["anchor_baseline"],
            "A_step_shrunk_loro_pfalse": sh["a_step"],
            "A_final_shrunk_loro_pfalse": sh["a_final"],
        }
        solved_rows_export.append(rec_row)

        if accepted:
            accepted_all.append(rec_row)
            if float(r["a_step"]) < 0.0:
                accepted_neg.append(rec_row)
                # Diagnose exact mechanisms active on this request:
                # Mechanism M_singleton_critic: N=1 singleton fell back to adv_gae[T] - gae_mean < 0!
                if int(r["anchor_group_size"]) == 1:
                    h_counts["H5a_singleton_critic_episode_mean_subtraction"] += 1
                else:
                    anchor_peers = [p for p in peers[_audit_bucket(r)] if p is not r]
                    if any(p["is_lingering_solved"] and p["u_step"] > r["u_step"] for p in anchor_peers):
                        h_counts["H5b_mixed_with_higher_lingering_utility"] += 1
                    if any(p["meta"]["finish_type"] == "accepted_finish" and p["u_step"] > r["u_step"]
                           and p["meta"]["v_co"] < r["meta"]["v_co"] for p in anchor_peers):
                        h_counts["H4_peer_accepted_finish_V_t_calibration_spread"] += 1
                if float(r["meta"]["imm_cost"]) < 0.0:
                    h_counts["H2_negative_imm_cost_on_finish_request"] += 1
                if float(r["a_gae"]) < 0.15 and float(r["u_mc"]) > 0.90:
                    h_counts["H3_gae_near_zero_vs_mc_near_one_scale_asymmetry"] += 1
                if terminal_residual is not None and abs(terminal_residual) <= 1e-12 and r["meta"]["imm_cost"] < 0:
                    h_counts["H1_terminal_mc_below_1_due_to_imm_cost"] += 1

    # Export full JSONL & CSV tables
    jsonl_path = out_dir / "02_solved_requests_table.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in solved_rows_export:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = out_dir / "02_solved_requests_table.csv"
    fields = (
        "request_id", "step", "suite_task", "phase", "request_finish_type", "finish_type",
        "episode_termination_type", "accepted_finish", "credited_as_solved_suffix_finish", "lingering_solved",
        "req_phys", "req_phys_bad", "imm_cost", "terminal_mc_minus_ret_plus_cost", "V_t", "V_next_same_t",
        "same_t_drift_sum", "U_MC", "A_GAE", "U_boot", "A_step", "A_macro", "A_final", "anchor_baseline",
        "anchor_M", "anchor_group_size", "n_accepted_in_anchor", "n_lingering_in_anchor",
        "anchor_baseline_shrunk_loro_pfalse", "A_step_shrunk_loro_pfalse", "A_final_shrunk_loro_pfalse",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(solved_rows_export)

    # Compare V_t between accepted_finish with A_step < 0 vs A_step >= 0 in M>=2 anchors
    m2_neg_vt = [x["V_t"] for x in accepted_all if x["anchor_M"] >= 2 and x["A_step"] < 0]
    m2_pos_vt = [x["V_t"] for x in accepted_all if x["anchor_M"] >= 2 and x["A_step"] >= 0]

    return {
        "total_episodes": total_eps,
        "missed_finish_episodes": missed_finish_eps,
        "request_finish_type_counts": dict(req_finish_counts),
        "episode_termination_counts": dict(ep_term_counts),
        "solved_requests_exported": len(solved_rows_export),
        "accepted_finish_total": len(accepted_all),
        "accepted_finish_neg_a_step_v1": len(accepted_neg),
        "accepted_finish_neg_a_step_rate_v1": _fraction(len(accepted_neg), len(accepted_all)),
        "accepted_finish_outside_solved_suffix": sum(not x["credited_as_solved_suffix_finish"] for x in accepted_all),
        "accepted_finish_terminal_mc_residual": _dist_summary([x["terminal_mc_minus_ret_plus_cost"] for x in accepted_all]),
        "accepted_finish_neg_a_final_v1": sum(1 for x in accepted_all if x["A_final"] < 0.0),
        "accepted_finish_neg_a_step_shrunk_loro": sum(1 for x in accepted_all if x["A_step_shrunk_loro_pfalse"] < 0.0),
        "accepted_finish_neg_a_final_shrunk_loro": sum(1 for x in accepted_all if x["A_final_shrunk_loro_pfalse"] < 0.0),
        "accepted_finish_A_step_stats_v1": _dist_summary([x["A_step"] for x in accepted_all]),
        "accepted_finish_A_final_stats_v1": _dist_summary([x["A_final"] for x in accepted_all]),
        "accepted_finish_V_t_stats": _dist_summary([x["V_t"] for x in accepted_all]),
        "accepted_finish_imm_cost_stats": _dist_summary([x["imm_cost"] for x in accepted_all]),
        "m2_neg_A_step_mean_V_t": round(_mean(m2_neg_vt), 6) if m2_neg_vt else None,
        "m2_pos_A_step_mean_V_t": round(_mean(m2_pos_vt), 6) if m2_pos_vt else None,
        "hypothesis_trigger_counts_on_neg": dict(h_counts),
        "sample_negative_accepted_finish_rows": accepted_neg[:25],
    }


# --------------------------------------------------------------------------- Task 0.3: Four-Way Aggregation Audit
def _analyze_four_way_aggregation(scored_b1: dict[str, Any], include_perc: bool, step_mode: str,
                                  table_path: Path | None = None) -> dict[str, Any]:
    evals: dict[str, dict[str, Any]] = {}
    for mode in GC.GIGPO_AGG_MODES:
        spec = {**scored_b1["gigpo_spec"], "step_mode": step_mode,
                "anchor_include_perc_called": include_perc, "agg_mode": mode}
        evals[mode] = _evaluate_credit_scheme(scored_b1, "gigpo", spec)

    # RepeatVisit, Consecutive Revisit Streak, and Within- vs Between-Rollout Variance Decomposition
    # (computed on the common anchor buckets of this include_perc + step_mode setting)
    by_anchor_ep: dict[tuple, dict[str, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in evals["request_equal"]["records"]:
        bkey = _audit_bucket(r)
        by_anchor_ep[bkey][r["meta"]["sid"]].append((r["pos_in_ep"], float(r["u_step"])))

    visit_counts: list[int] = []
    max_consec_streaks: list[int] = []
    within_rollout_vars: list[float] = []
    between_rollout_vars: list[float] = []
    paired_within_vars = []
    lagged, following = [], []

    for bkey, ep_dict in by_anchor_ep.items():
        ep_means = []
        ep_vars = []
        anchor_mean = _mean([_mean([u for _, u in visits]) for visits in ep_dict.values()])
        for sid, pairs in ep_dict.items():
            pairs_s = sorted(pairs, key=lambda x: x[0])
            visit_counts.append(len(pairs_s))
            # Longest consecutive pos_in_ep streak in this anchor
            best_streak, cur_streak = 1, 1
            for k in range(1, len(pairs_s)):
                if pairs_s[k][0] == pairs_s[k - 1][0] + 1:
                    cur_streak += 1
                    best_streak = max(best_streak, cur_streak)
                else:
                    cur_streak = 1
            max_consec_streaks.append(best_streak)
            us = [u for _, u in pairs_s]
            ep_means.append(_mean(us))
            ep_vars.append(_std(us) ** 2)
            # Successive visits by one rollout to the same physical anchor,
            # after removing that anchor's rollout-equal utility mean.
            lagged.extend(u - anchor_mean for u in us[:-1])
            following.extend(u - anchor_mean for u in us[1:])
            if len(us) >= 2:
                within_rollout_vars.append(_std(us) ** 2)
        if len(ep_means) >= 2:
            between_rollout_vars.append(_std(ep_means) ** 2)
            paired_within_vars.append(_mean(ep_vars))

    # Population variance decomposition with equal weights for multi-rollout
    # anchors and for rollouts within each anchor. This is not an ICC estimator.
    between_fraction = _fraction(sum(between_rollout_vars), sum(between_rollout_vars) + sum(paired_within_vars))

    # Verify exact LORO mathematical invariants on real Wave-1 data
    raw_recs = evals["raw_loro"]["records"]
    m1_nonzero_violations = 0
    shrink_ratio_max_err = 0.0
    shared_baseline_violations = 0
    external_baseline_violations = 0
    intra_order_inversions = 0

    by_bkey_sid_raw: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    all_indices = {mode: _records_by_request(ev["records"]) for mode, ev in evals.items()}
    ref_index = all_indices["request_equal"]
    if any(ref_index.keys() != other.keys() for other in all_indices.values()):
        raise AuditDataError("Four-way comparisons require identical archived request identities")
    for r_raw in raw_recs:
        r_shr = all_indices["shrunk_loro"][_request_key(r_raw)]
        m = int(r_raw["anchor_M"])
        if m == 1:
            if (abs(r_raw["a_step"]) > 1e-12 or abs(r_shr["a_step"]) > 1e-12
                    or r_raw["anchor_baseline"] is not None or r_shr["anchor_baseline"] is not None):
                m1_nonzero_violations += 1
        else:
            expected = ((m - 1.0) / m) * float(r_raw["a_step"])
            shrink_ratio_max_err = max(shrink_ratio_max_err, abs(float(r_shr["a_step"]) - expected))
        by_bkey_sid_raw[(_audit_bucket(r_raw), r_raw["meta"]["sid"])].append(r_raw)

    for (bkey, sid), grp in by_bkey_sid_raw.items():
        if grp[0]["anchor_M"] == 1:
            continue
        peer_means = [_mean([u for _, u in visits]) for peer, visits in by_anchor_ep[bkey].items() if peer != sid]
        expected = math.fsum(peer_means) / len(peer_means)
        baselines = [r["anchor_baseline"] for r in grp]
        if any(not math.isclose(b, expected, abs_tol=1e-12) for b in baselines):
            external_baseline_violations += 1
        if len(set(baselines)) != 1:
            shared_baseline_violations += 1
        for i, left in enumerate(grp):
            for right in grp[i + 1:]:
                du = left["u_step"] - right["u_step"]
                da = left["a_step"] - right["a_step"]
                if abs(du) > 1e-12 and du * da <= 0:
                    intra_order_inversions += 1

    # Mode-by-mode stats and pairwise correlations
    per_mode_summary: dict[str, Any] = {}
    for mode in GC.GIGPO_AGG_MODES:
        recs = [all_indices[mode][k] for k in ref_index]
        a_steps = [float(r["a_step"]) for r in recs]
        a_finals = [float(r["a_final"]) for r in recs]
        # Within-anchor Spearman rank correlation vs request_equal on M>=2 anchors
        by_bk: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
        for r_m, r_ref in zip(recs, ref_index.values()):
            if r_m["anchor_M"] >= 2:
                by_bk[_audit_bucket(r_m)].append((float(r_m["a_step"]), float(r_ref["a_step"])))
        rhos = [_spearman([p[0] for p in ps], [p[1] for p in ps]) for ps in by_bk.values() if len(ps) >= 2]
        rhos_clean = [x for x in rhos if x is not None]
        het = _anchor_heterogeneity_stats(evals[mode])
        per_mode_summary[mode] = {
            "A_step": _dist_summary(a_steps),
            "A_final": _dist_summary(a_finals),
            "mean_abs_A_step": round(_mean([abs(x) for x in a_steps]), 6),
            "anchor_baseline": _dist_summary([r["anchor_baseline"] for r in recs if r["anchor_baseline"] is not None]),
            "within_anchor_spearman_vs_req_equal_m_ge2": round(_mean(rhos_clean), 6) if rhos_clean else None,
            "within_anchor_spearman_defined_anchors": len(rhos_clean),
            "global_spearman_A_step_vs_req_equal": _spearman(
                a_steps, [float(x["a_step"]) for x in evals["request_equal"]["records"]]
            ),
            "global_spearman_A_final_vs_req_equal": _spearman(
                a_finals, [float(x["a_final"]) for x in evals["request_equal"]["records"]]
            ),
            "request_m_counts": het["request_m_counts"],
            "anchor_m_counts": het["anchor_m_counts"],
            "key_state_m_ge2_coverage": het["key_state_m_ge2_coverage"],
        }

    if table_path is not None:
        with table_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["step", "sid", "request_index", "anchor", "M", "N", "aggregation",
                             "step_mode", "include_perc", "utility", "baseline", "micro_raw", "micro", "macro", "combined"])
            for key, ref in ref_index.items():
                for mode, index in all_indices.items():
                    r = index[key]
                    writer.writerow([*key, json.dumps(ref["anchor_key"]), ref["anchor_M"], ref["anchor_group_size"], mode,
                                     step_mode, include_perc, r["u_step"], r["anchor_baseline"], r["a_step_raw"],
                                     r["a_step"], r["a_macro"], r["a_final"]])
    visit_dist = Counter(v if v <= 5 else 6 for v in visit_counts)
    streak_dist = Counter(s if s <= 5 else 6 for s in max_consec_streaks)

    return {
        "include_perc_called": include_perc,
        "step_mode": step_mode,
        "modes": per_mode_summary,
        "visit_count_distribution": {("6+" if k == 6 else str(k)): visit_dist[k] for k in sorted(visit_dist)},
        "max_consecutive_revisit_distribution": {("6+" if k == 6 else str(k)): streak_dist[k] for k in sorted(streak_dist)},
        "within_rollout_utility_variance": _mmp90(within_rollout_vars),
        "between_rollout_utility_variance": _mmp90(between_rollout_vars),
        "between_rollout_variance_fraction": between_fraction,
        "within_rollout_successive_visit_corr": _pearson(lagged, following),
        "successive_visit_pairs": len(lagged),
        "invariant_checks": {
            "m1_nonzero_violations": m1_nonzero_violations,
            "shrinkage_ratio_max_abs_err": shrink_ratio_max_err,
            "shared_baseline_violations": shared_baseline_violations,
            "external_baseline_violations": external_baseline_violations,
            "intra_rollout_order_inversions": intra_order_inversions,
        },
        "_evals": evals,
    }


# --------------------------------------------------------------------------- Task 0.5: GAE/MC Compatibility & Macro/Micro
def _analyze_task05(scored_b1: dict[str, Any], include_perc: bool) -> dict[str, Any]:
    base_spec = {**scored_b1["gigpo_spec"], "anchor_include_perc_called": include_perc, "agg_mode": "shrunk_loro"}
    ref_eval = _evaluate_credit_scheme(scored_b1, "gigpo", base_spec)
    recs = ref_eval["records"]

    gaes = [float(r["a_gae"]) for r in recs]
    mcs = [float(r["u_mc"]) for r in recs]
    outcomes = [float(r["ret"]) for r in recs]  # terminal reward, before request costs
    total_returns = [float(r["total_return"]) for r in recs]
    host_bins = [1.0 if r["meta"]["host_success"] else 0.0 for r in recs]

    # Within-anchor Spearman rank correlation between GAE and MC (on M>=2 anchors)
    by_bk: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for r in recs:
        if r["anchor_M"] >= 2:
            by_bk[_audit_bucket(r)].append((float(r["a_gae"]), float(r["u_mc"])))
    anchor_gae_mc_rhos = [x for x in (_spearman([p[0] for p in ps], [p[1] for p in ps]) for ps in by_bk.values() if len(ps) >= 2) if x is not None]

    # Per-phase GAE vs MC breakdown
    by_phase_gae: dict[str, list[float]] = defaultdict(list)
    by_phase_mc: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        ph = r["row"]["phase"]
        by_phase_gae[ph].append(float(r["a_gae"]))
        by_phase_mc[ph].append(float(r["u_mc"]))

    # 5 Utility forms comparison (under fixed agg_mode="shrunk_loro" so singleton="critic" does not confound!)
    five_forms_specs = [
        ("a_raw_boot_v1", {"step_mode": "boot"}, None),
        ("b_standardized_blend", {"step_mode": "boot"}, "std_blend"),
        ("c_pure_gae", {"step_mode": "gae", "mc_blend": 0.0}, None),
        ("d_pure_mc", {"step_mode": "mc", "mc_blend": 1.0}, None),
        ("e_residual_mc", {"step_mode": "mc", "mc_blend": 1.0}, "residual_mc"),
    ]
    five_forms_out: dict[str, Any] = {}
    for fname, sp_over, u_over in five_forms_specs:
        ev = _evaluate_credit_scheme(scored_b1, "gigpo", {**base_spec, **sp_over}, utility_override=u_over)
        five_forms_out[fname] = _macro_micro_metrics(ev["records"])

    # Boot vs MC x 4 agg_modes matrix
    grid_out: dict[str, Any] = {}
    for smode in ("boot", "mc"):
        for amode in GC.GIGPO_AGG_MODES:
            ev = _evaluate_credit_scheme(
                scored_b1,
                "gigpo",
                {**base_spec, "step_mode": smode, "agg_mode": amode},
            )
            grid_out[f"{smode}__{amode}"] = _macro_micro_metrics(ev["records"])

    return {
        "include_perc_called": include_perc,
        "gae_summary": {
            **_dist_summary(gaes),
            "outcome_return_pearson": _pearson(gaes, outcomes),
            "total_return_with_costs_pearson": _pearson(gaes, total_returns),
            "host_success_pearson": _pearson(gaes, host_bins),
        },
        "mc_summary": {
            **_dist_summary(mcs),
            "outcome_return_pearson": _pearson(mcs, outcomes),
            "total_return_with_costs_pearson": _pearson(mcs, total_returns),
            "host_success_pearson": _pearson(mcs, host_bins),
        },
        "gae_vs_mc_global_pearson": _pearson(gaes, mcs),
        "gae_vs_mc_global_spearman": _spearman(gaes, mcs),
        "gae_vs_mc_within_anchor_spearman_mean": round(_mean(anchor_gae_mc_rhos), 6) if anchor_gae_mc_rhos else None,
        "per_phase_gae_mc": {
            ph: {"gae": _dist_summary(by_phase_gae[ph]), "mc": _dist_summary(by_phase_mc[ph])}
            for ph in sorted(by_phase_gae)
        },
        "five_utility_forms_shrunk_loro": five_forms_out,
        "boot_mc_x_four_agg_grid": grid_out,
    }


def _macro_micro_metrics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    a_mac = [float(r["a_macro"]) for r in recs]
    a_stp = [float(r["a_step"]) for r in recs]
    a_fin = [float(r["a_final"]) for r in recs]
    abs_mac = _mean([abs(x) for x in a_mac])
    abs_stp = _mean([abs(x) for x in a_stp])
    weighted_step = [combined - macro for combined, macro in zip(a_fin, a_mac)]
    abs_weighted = _mean([abs(x) for x in weighted_step])

    # Critical Request Sign-Flip Rates:
    # Use physical transitions with an observed successor at the same time index.
    # R_terminal - V_t is a terminal residual and cannot measure physical progress.
    good_in_fail = [
        r for r in recs
        if (not r["meta"]["host_success"])
        and float(r["a_macro"]) < -1e-6
        and r["row"]["req_phys"] > 0 and r["meta"]["v_next_same_t"] is not None
        and r["meta"]["delta_v_same_t"] >= 0.08
    ]
    good_flip_final_pos = sum(1 for r in good_in_fail if float(r["a_final"]) > 0.0)
    good_micro_pos = sum(1 for r in good_in_fail if float(r["a_step"]) > 0.0)

    # 2. Bad regression / error (delta_v_same_t <= -0.08 or req_phys_bad > 0) inside SUCCESSFUL episode (host_success == True and a_macro > 0)
    bad_in_succ = [
        r for r in recs
        if r["meta"]["host_success"]
        and float(r["a_macro"]) > 1e-6
        and r["row"]["req_phys"] > 0
        and ((r["meta"]["v_next_same_t"] is not None and r["meta"]["delta_v_same_t"] <= -0.08)
             or r["row"]["req_phys_bad"] > 0)
    ]
    bad_flip_final_neg = sum(1 for r in bad_in_succ if float(r["a_final"]) < 0.0)
    bad_micro_neg = sum(1 for r in bad_in_succ if float(r["a_step"]) < 0.0)

    grasp_in_fail = [r for r in good_in_fail if r["row"]["req_type"] == "grasp_close"]
    # Keep completion-token length separate from the number of requests per episode.
    by_tokens: dict[str, list[float]] = defaultdict(list)
    len_buckets: dict[str, list[float]] = {"short_le10": [], "med_11_25": [], "long_gt25": []}
    for r in recs:
        n_tokens = r["meta"].get("completion_length")
        token_bucket = ("missing" if n_tokens is None else "le128" if n_tokens <= 128
                        else "129_512" if n_tokens <= 512 else "gt512")
        by_tokens[token_bucket].append(float(r["a_step"]))
        n_ep = int(r["n_ep_requests"])
        k_len = "short_le10" if n_ep <= 10 else ("med_11_25" if n_ep <= 25 else "long_gt25")
        len_buckets[k_len].append(abs(float(r["a_step"])))

    return {
        "std_A_macro": round(_std(a_mac), 6),
        "std_A_step": round(_std(a_stp), 6),
        "std_A_final": round(_std(a_fin), 6),
        "mean_abs_A_macro": round(abs_mac, 6),
        "mean_abs_A_step": round(abs_stp, 6),
        "corr_macro_micro": _pearson(a_mac, a_stp),
        "micro_abs_share": _fraction(abs_weighted, abs_mac + abs_weighted),
        "micro_var_to_final_var": _fraction(_std(weighted_step) ** 2, _std(a_fin) ** 2),
        "nonzero_A_step_frac": _fraction(sum(1 for x in a_stp if abs(x) > 1e-9), len(a_stp)),
        "good_progress_in_failed_ep": {
            "n": len(good_in_fail),
            "micro_positive_rate": _fraction(good_micro_pos, len(good_in_fail)),
            "final_sign_flip_to_pos_rate": _fraction(good_flip_final_pos, len(good_in_fail)),
        },
        "good_grasp_in_failed_ep": {
            "n": len(grasp_in_fail),
            "final_sign_flip_to_pos_rate": _fraction(sum(r["a_final"] > 0 for r in grasp_in_fail), len(grasp_in_fail)),
        },
        "bad_step_in_success_ep": {
            "n": len(bad_in_succ),
            "micro_negative_rate": _fraction(bad_micro_neg, len(bad_in_succ)),
            "final_sign_flip_to_neg_rate": _fraction(bad_flip_final_neg, len(bad_in_succ)),
        },
        "A_step_by_request_completion_tokens": {k: _dist_summary(v) for k, v in by_tokens.items()},
        "mean_abs_A_step_by_ep_length": {
            k: round(_mean(vs), 6) if vs else None for k, vs in len_buckets.items()
        },
    }


# --------------------------------------------------------------------------- Task 0.6: Tier 1 + Tier 2 Stability & Gradients
def _is_pure_perception(r: dict[str, Any]) -> bool:
    row = r["row"]
    return row["req_perc"] > 0 and row["req_phys"] == 0 and not r["meta"]["called_finish"]


def _classify_event_category(r: dict[str, Any], following: dict[str, Any] | None = None) -> str:
    finish_type = r["meta"]["finish_type"]
    if finish_type in ("accepted_finish", "false_finish", "rejected_finish"):
        return finish_type
    if r["is_lingering_solved"]:
        return "lingering_solved"
    if _is_pure_perception(r):
        return "pure_perception"
    q = r["row"]
    if q["req_type"] == "grasp_close":
        # Independent outcome proxy: a close followed by newly holding the same target.
        # A final request has no subsequent observation. Multiple moves within one
        # request cannot identify the effect of a particular gripper command.
        if (following is None or q.get("active_goal") != following.get("active_goal")
                or q.get("active_goal") is None or q.get("_held") is not False):
            return "grasp_outcome_unobserved"
        goals = following.get("goal_ids") or []
        target = following["active_goal"]
        if target not in goals:
            return "grasp_outcome_unobserved"
        index = goals.index(target)
        positions = following.get("goal_tp") or []
        if index >= len(positions) or not _trace_xyz(positions[index]) or not _trace_xyz(following.get("eef")):
            return "grasp_outcome_unobserved"
        if type(following.get("_held")) is bool:
            return "successful_grasp" if following["_held"] else "failed_grasp"
        return "grasp_outcome_unobserved"
    if q["req_phys_bad"] > 0:
        return "failed_or_incomplete_physical_call"
    if q["req_phys"] > 0:
        return "other_physical_request"
    return "neutral_or_query"


def _tier1_stability_metrics(ev: dict[str, Any]) -> dict[str, Any]:
    recs = ev["records"]
    scaled = [float(r["a_scaled"]) for r in recs]
    raw = [float(r["a_final"]) for r in recs]
    indices = [float(r["request_index"]) for r in recs]
    rows = {(r["meta"]["sid"], r["request_index"]): r["row"] for r in recs}
    by_event: dict[str, list[float]] = defaultdict(list)
    perception = []
    length_credit = defaultdict(list)
    length_pairs = []
    for r, advantage in zip(recs, scaled):
        following = rows.get((r["meta"]["sid"], r["request_index"] + 1))
        by_event[_classify_event_category(r, following)].append(advantage)
        # The quality-mass denominator includes all measured requests; category priority
        # (e.g. a perception call after success) must not remove these perception requests.
        if _is_pure_perception(r):
            perception.append(advantage)
        length = r["meta"].get("completion_length")
        if type(length) is int and length > 0:
            band = "<=128" if length <= 128 else "129-512" if length <= 512 else ">512"
            length_credit[band].append(advantage)
            length_pairs.append((length, abs(advantage)))

    good = by_event["successful_grasp"]
    bad = by_event["failed_grasp"]
    d = None
    if len(good) >= 2 and len(bad) >= 2:
        pooled = math.sqrt(((len(good) - 1) * _std(good, 1) ** 2 + (len(bad) - 1) * _std(bad, 1) ** 2)
                           / (len(good) + len(bad) - 2))
        if pooled > 0:
            d = round((_mean(good) - _mean(bad)) / pooled, 6)
    accepted, lingering = by_event["accepted_finish"], by_event["lingering_solved"]
    return {
        "scaled_advantage": _dist_summary(scaled), "raw_advantage": _dist_summary(raw),
        "scaled_advantage_variance": _std(scaled) ** 2 if scaled else None,
        "corr_req_idx_with_A_scaled": _pearson(indices, scaled),
        "corr_req_idx_with_abs_A_scaled": _pearson(indices, [abs(v) for v in scaled]),
        "corr_macro_with_micro": _pearson([r["a_macro"] for r in recs], [r["a_final"] - r["a_macro"] for r in recs]),
        "completion_length_measured": len(length_pairs),
        "completion_length_missing": len(recs) - len(length_pairs),
        "corr_completion_tokens_with_abs_A": _pearson([p[0] for p in length_pairs], [p[1] for p in length_pairs]),
        "credit_by_completion_tokens": {band: _dist_summary(values) for band, values in length_credit.items()},
        "pure_perception_requests": len(perception),
        "pure_perception_request_share": _fraction(len(perception), len(recs)),
        "pure_perception_abs_mass_share": _fraction(sum(map(abs, perception)), sum(map(abs, scaled))),
        "pure_perception_mean_signed_A": _mean(perception) if perception else None,
        "grasp_separation_cohen_d": d,
        "grasp_definition": "request-level close followed by same-target held/lifted kinematic proxy at the next mark",
        "accepted_minus_lingering_mean_gap": round(_mean(accepted) - _mean(lingering), 6) if accepted and lingering else None,
        "event_credit_breakdown": {name: _dist_summary(values) for name, values in sorted(by_event.items())},
    }


def _idle_gradient_device(physical_id: int) -> tuple[Any, dict[str, Any]]:
    """Ask NVML about only the requested card, then map its PCI address in CUDA's visible namespace."""
    import ctypes
    import xml.etree.ElementTree as ET

    if physical_id not in ALLOWED_GPUS:
        raise ValueError(f"Gradient diagnostics require a physical GPU in {sorted(ALLOWED_GPUS)}")
    evidence = {"gpu_id": physical_id}
    try:
        query = subprocess.run(["nvidia-smi", "-i", str(physical_id), "-q", "-x"],
                               capture_output=True, text=True, check=True, timeout=10)
        card = ET.fromstring(query.stdout).find("gpu")
        if card is None or not card.findtext("uuid") or not card.findtext("pci/pci_bus_id"):
            return None, {**evidence, "reason": "physical_gpu_identity_unavailable"}
        evidence.update(gpu_uuid=card.findtext("uuid"), pci_bus_id=card.findtext("pci/pci_bus_id"))
        processes = card.find("processes")
        if processes is None or (processes.text or "").strip() or processes.findall("process_info"):
            return None, {**evidence, "reason": "physical_gpu_occupied_or_process_list_unavailable"}
        # IGPU, MIG slices and hidden devices must not be mistaken for the physical GPU.
        if card.findtext("mig_mode/current_mig") == "Enabled":
            return None, {**evidence, "reason": "requires_a_whole_physical_gpu"}
        import uuid
        driver = ctypes.CDLL("libcuda.so.1")
        local = ctypes.c_int()
        domain, remainder = evidence["pci_bus_id"].split(":", 1)
        bus = f"{int(domain, 16):04x}:{remainder}"
        # The driver API returns an ordinal in this process (including CUDA_VISIBLE_DEVICES).
        if driver.cuInit(0) or driver.cuDeviceGetByPCIBusId(ctypes.byref(local), bus.encode("ascii")):
            return None, {**evidence, "reason": "requested_physical_gpu_not_visible"}
        raw_uuid = (ctypes.c_ubyte * 16)()
        if driver.cuDeviceGetUuid(ctypes.byref(raw_uuid), local) or (
                "GPU-" + str(uuid.UUID(bytes=bytes(raw_uuid))) != evidence["gpu_uuid"]):
            return None, {**evidence, "reason": "cuda_uuid_does_not_match_requested_physical_gpu"}
    except (OSError, subprocess.SubprocessError, ET.ParseError) as exc:
        return None, {**evidence, "reason": f"gpu_preflight_unavailable: {exc}"}
    device = torch.device("cuda", local.value)
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info(device)
    evidence.update(cuda_visible_ordinal=local.value, free_gib=round(free / 2**30, 2), total_gib=round(total / 2**30, 2))
    if free < 42 * 2**30:
        return None, {**evidence, "reason": "less_than_42_GiB_free"}
    return device, evidence


def _gradient_sketch(model: Any, device: Any, width: int) -> tuple[torch.Tensor, float]:
    """CountSketch of the actual backward gradient, using the same signed hash for every request."""
    sketch = torch.zeros(width, dtype=torch.float32, device=device)
    exact_sq = torch.zeros((), dtype=torch.float64, device=device)
    gen = torch.Generator(device=device)
    for param_index, p in enumerate(model.parameters()):
        if p.grad is None:
            continue
        gen.manual_seed(91381 + param_index)
        for chunk in p.grad.detach().reshape(-1).split(262144):
            v = chunk.float()
            exact_sq += v.square().sum(dtype=torch.float64)
            code = torch.randint(2 * width, (v.numel(),), generator=gen, device=device)
            sign = (code >= width).to(v.dtype).mul_(2).sub_(1)
            sketch.scatter_add_(0, code.remainder_(width), v * sign)
    return sketch.double().cpu(), math.sqrt(float(exact_sq.item()))


def _gradient_metrics(vectors: list[torch.Tensor]) -> dict[str, Any]:
    mat = torch.stack(vectors)
    count = len(vectors)
    mean = mat.mean(dim=0)
    signal = float(mean.square().sum())
    variance = float((mat - mean).square().sum() / (count - 1))
    debiased_signal = signal - variance / count
    norms = mat.norm(dim=1).tolist()
    return {
        "n_groups_B": count, "mean_group_grad_norm": _mean(norms), "std_group_grad_norm": _std(norms),
        "batch_mean_grad_norm": math.sqrt(signal), "trace_cov_S": variance, "g_bar_norm_sq": signal,
        "g_true_sq_unbiased": debiased_signal, "B_noise_plugin": variance / signal if signal > 0 else None,
        "B_noise_unbiased_mccandlish": variance / debiased_signal if debiased_signal > 0 else None,
        "grad_snr_plugin": signal / variance if variance > 0 else None,
    }


def _tier2_gradient_diagnostics(scored_b1: dict[str, Any], schemes: dict[str, dict[str, Any]],
                                base_model_path: Path, cfg: dict[str, Any],
                                gpu_id: int | None, max_groups: int) -> dict[str, Any]:
    """Compare only the task policy-gradient term, at a common checkpoint and on identical archived draws."""
    resource = "One idle GPU 0-3, at least 42 GiB free; one checkpointed forward/backward per selected archived request."
    if gpu_id is None:
        return {"executed": False, "reason": "no_gradient_gpu_flag_provided", "resource_estimate": resource}
    if max_groups < 2:
        raise ValueError("Gradient covariance needs at least two independent start groups")
    if not base_model_path.is_dir():
        return {"executed": False, "reason": f"base_model_missing:{base_model_path}"}

    groups = []
    for step, st in sorted(scored_b1["steps"].items()):
        by_key = defaultdict(list)
        for i, rec in st["ep_records"].items():
            key = st["group_keys"][i]
            if key is not None:
                by_key[key].append(rec)
        for key, members in by_key.items():
            if len(members) == 4 and all(m["_rollout_row"].get("_training_sample_path") for m in members):
                groups.append((step, key, members))
    # A fixed draw from complete groups. Flat-return groups are informative for noise estimates too.
    random.Random(17).shuffle(groups)
    groups = groups[:max_groups]
    if len(groups) < 2:
        return {"executed": False, "reason": "fewer_than_two_complete_groups_with_retained_training_samples",
                "n_groups": len(groups), "resource_estimate": resource}
    device, evidence = _idle_gradient_device(gpu_id)
    if device is None:
        return {"executed": False, "resource_estimate": resource, **evidence}

    import raw_request_training as RRT
    import train as T
    from rollout_storage import read_rollout_json
    from transformers import AutoModelForImageTextToText, AutoProcessor

    start = time.monotonic()
    width = 4096
    torch.cuda.reset_peak_memory_stats(device)
    group_vectors = {name: [] for name in schemes}
    macro_sum = {name: torch.zeros(width, dtype=torch.float64) for name in schemes}
    selected_sids = {str(m["_rollout_row"]["sid"]) for _, _, members in groups for m in members}
    macro_credit = {
        name: {(r["meta"]["sid"], r["request_index"]):
               r["a_macro"] / r["sigma_step"]
               for r in ev["records"] if r["meta"]["sid"] in selected_sids}
        for name, ev in schemes.items()
    }
    norm_errors = []
    sampled_groups = []
    passes = 0
    norm_mode = cfg["loss_normalization"]
    low, high = cfg["ratio_mask_low"], cfg["ratio_mask_high"]
    band = (low, high) if low is not None else None
    hard_max = min(cfg["max_seq_tokens"], cfg["hard_max_tokens"])
    withhold_pure_error = cfg.get("code_reward_weight", 0) > 0
    try:
        processor = AutoProcessor.from_pretrained(str(base_model_path), local_files_only=True)
        image_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        model = AutoModelForImageTextToText.from_pretrained(str(base_model_path), local_files_only=True,
                                                            dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
        model.model.visual.requires_grad_(False)
        model.config.use_cache = False
        # Transformers activation checkpointing runs in train mode. Reset the RNG per
        # request; every scheme reuses the *same* backward, including any dropout mask.
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for step, key, members in groups:
            vecs = {name: torch.zeros(width, dtype=torch.float64) for name in schemes}
            draws = []
            raws = [read_rollout_json(m["_rollout_row"]["_training_sample_path"]) for m in members]
            group_tokens = sum(RRT.validate_rollout(raw)[1] for raw in raws)
            for m, raw in zip(members, raws):
                sid = str(m["_rollout_row"]["sid"])
                response_ids = {r["request_index"]: r.get("response_id") for r in raw["requests"]}
                driver_ids = {rid: idx for idx, rid in m["rids"].items() if rid}
                if len(driver_ids) != sum(bool(rid) for rid in m["rids"].values()):
                    raise AuditDataError(f"Non-unique response IDs for gradient alignment in {sid}")
                built, full_tokens = RRT.build_request_samples(raw, processor, image_pad_id=image_pad, hard_max_tokens=hard_max)
                denominator = len(members) * full_tokens if norm_mode == "trajectory_mean" else group_tokens
                for s in built:
                    ri = driver_ids.get(response_ids[s["request_index"]])
                    if ri is None or any((sid, ri) not in ev["scaled_map"] for ev in schemes.values()):
                        raise AuditDataError(f"Missing common advantage for {sid} proxy request {s['request_index']}")
                    if cfg["score_centering"] and "topk_ids" not in s:
                        raise AuditDataError(f"Missing sampler top-k for {sid} request {ri}")
                    if withhold_pure_error and "token_pure_error" not in s:
                        raise AuditDataError(f"Missing code-effect field for {sid} request {ri}")
                    inputs = {"input_ids": s["input_ids"].unsqueeze(0).to(device),
                              "attention_mask": torch.ones((1, s["length"]), dtype=torch.long, device=device)}
                    if "pixel_values" in s:
                        inputs.update(pixel_values=s["pixel_values"].to(device, dtype=torch.bfloat16),
                                      image_grid_thw=s["image_grid_thw"].to(device),
                                      mm_token_type_ids=(inputs["input_ids"] == image_pad).long())
                    model.zero_grad(set_to_none=True)
                    torch.cuda.manual_seed(17 + passes)
                    sample = {k: v for k, v in s.items() if k != "token_credit"}
                    sample["advantage"] = 1.0
                    loss, _, _ = T.sample_loss(model, model.model, model.lm_head, inputs, s["mask"].unsqueeze(0).to(device),
                                               sample, score_centering=cfg["score_centering"], ratio_band=band,
                                               is_cap=cfg.get("is_cap"), kl_beta=0.0, code_weight=0.0,
                                               full_completion_tokens=denominator, world_size=1)
                    loss.backward()
                    sketch, exact_norm = _gradient_sketch(model, device, width)
                    if not math.isfinite(exact_norm) or not bool(torch.isfinite(sketch).all()):
                        raise AuditDataError(f"Nonfinite task gradient for {sid} request {ri}")
                    if exact_norm > 0:
                        norm_errors.append(abs(float(sketch.norm()) - exact_norm) / exact_norm)
                    pure_error = withhold_pure_error and bool(s["token_pure_error"].all())
                    for name, ev in schemes.items():
                        a = ev["scaled_map"][(sid, ri)]
                        if not (pure_error and a > 0):
                            vecs[name].add_(sketch, alpha=a)
                            macro_sum[name].add_(sketch, alpha=macro_credit[name][(sid, ri)])
                    draws.append({"sid": sid, "request_index": ri, "inclusion_weight": s["weight"],
                                  "objective_token_denominator": denominator})
                    passes += 1
            for name in schemes:
                group_vectors[name].append(vecs[name])
            sampled_groups.append({"step": step, "start_group": key, "selected_requests": draws})
    except (torch.cuda.OutOfMemoryError, AuditDataError, RRT.InvalidRollout) as exc:
        return {"executed": False, "reason": f"{type(exc).__name__}: {exc}", "completed_requests": passes, **evidence}

    scheme_stats = {}
    for name, vectors in group_vectors.items():
        macro = macro_sum[name] / len(groups)
        micro = torch.stack(vectors).mean(0) - macro
        norm_macro, norm_micro = float(macro.norm()), float(micro.norm())
        scheme_stats[name] = {**_gradient_metrics(vectors), "batch_macro_gradient_norm": norm_macro,
                              "batch_micro_gradient_norm": norm_micro,
                              "micro_gradient_norm_share": _fraction(norm_micro, norm_macro + norm_micro)}
    return {
        "executed": True, **evidence, "checkpoint": str(base_model_path),
        "objective": "task policy gradient only (KL and auxiliary code-cost terms excluded), bf16, frozen vision tower",
        "normalization": norm_mode, "selection": "seed 17, complete archived groups of four, recorded request inclusion weights",
        "sampled_groups": sampled_groups, "n_groups_evaluated": len(groups), "n_request_backward_passes": passes,
        "sketch_dim": width, "sketch_method": "CountSketch; common signed coordinate hash, approximate group norms",
        "jl_norm_mean_rel_error": _mean(norm_errors) if norm_errors else None,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "wall_time_s": round(time.monotonic() - start, 1), "weight_updates_performed": 0,
        "schemes": scheme_stats,
    }


# --------------------------------------------------------------------------- Task 0.7: Pure Kinematic Sub-action Trace Audit
def _trace_xyz(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(
        type(x) in (int, float) and math.isfinite(x) for x in value
    )


def _trace_snapshot(snapshot: dict[str, Any] | None) -> bool:
    return bool(snapshot and not snapshot.get("error") and _trace_xyz(snapshot.get("eef"))
                and isinstance(snapshot.get("goal_states"), dict) and snapshot["goal_states"])


def _trace_distance(snapshot: dict[str, Any], goal: str | None) -> tuple[str, float] | None:
    state = snapshot.get("goal_states", {}).get(goal) or {}
    distance, unit = state.get("distance_to_goal"), state.get("distance_unit")
    if not state.get("error") and type(distance) in (int, float) and math.isfinite(distance) and unit in ("m", "normalized"):
        return unit, float(distance)
    return None


def _audit_kinematic_subaction_traces(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """Attribute (mark[t].call_index, mark[t+1].call_index] to t. Never join states across a missing action."""
    count = Counter()
    missing = Counter()
    capabilities = Counter()
    moves_per_request = Counter()
    spreads, ranges = defaultdict(list), defaultdict(list)
    for bundle in bundles:
        for rollout in bundle["rollouts"]:
            if rollout.get("verdict") in PC.SKIP_VERDICTS:
                continue
            count["candidate_episodes"] += 1
            directory = rollout.get("_resolved_ep_dir")
            if not directory:
                missing["episode_directory"] += 1
                continue
            path = Path(directory)
            marks = _read_jsonl(path / "hidden_request_marks.jsonl")
            if not marks:
                missing["absent_or_empty_marks"] += 1
                continue
            if not (path / "calls.jsonl").is_file():
                missing["absent_calls_file"] += 1
                continue
            calls = _read_jsonl(path / "calls.jsonl")
            cids = [c.get("call_index") for c in calls]
            bounds = [m.get("call_index") for m in marks]
            rids = [m.get("request_index") for m in marks]
            if (any(type(i) is not int for i in rids + bounds)
                    or any(y != x + 1 for x, y in zip(rids, rids[1:]))
                    or any(y < x for x, y in zip(bounds, bounds[1:]))):
                missing["invalid_request_marks"] += 1
                continue
            if (any(type(i) is not int for i in cids)
                    or any(y != x + 1 for x, y in zip(cids, cids[1:]))
                    or (cids and cids[0] > bounds[0] + 1)
                    or (cids[-1] if cids else 0) < bounds[-1]):
                missing["duplicate_missing_or_unordered_call_index_episode"] += 1
                continue
            count["episodes"] += 1
            objects = _read_jsonl(path / "hidden_object_audit.jsonl")
            if objects:
                count["object_logs"] += 1
            else:
                missing["absent_or_empty_object_log"] += 1
            # finish() writes a second snapshot at the last public call's index.
            posts = {}
            for obs in objects:
                if obs.get("capability") in ("reset", "finish"):
                    continue
                idx = obs.get("call_index")
                if type(idx) is int:
                    posts[idx] = obs if idx not in posts else None

            cursor = 0
            while cursor < len(calls) and cids[cursor] <= bounds[0]:
                cursor += 1
            missing["calls_before_first_mark"] += cursor
            for k, mark in enumerate(marks):
                end = bounds[k + 1] if k + 1 < len(marks) else (cids[-1] if cids else 0)
                start = cursor
                while cursor < len(calls) and cids[cursor] <= end:
                    cursor += 1
                req_calls = calls[start:cursor]
                count["requests"] += 1
                count["multi_call"] += len(req_calls) >= 2
                if any(type(c.get("consumes_action")) is not bool for c in req_calls):
                    missing["request_with_unknown_action_class"] += 1
                    continue
                count["requests_with_action_class"] += 1
                phys = [c for c in req_calls if c["consumes_action"]]
                count["multi_phys"] += len(phys) >= 2
                count["actions"] += len(phys)
                outcomes = [c.get("success") for c in phys]
                if len(phys) >= 2 and all(type(outcome) is bool for outcome in outcomes):
                    count["multi_with_outcomes"] += 1
                    count["mixed"] += len(set(outcomes)) == 2
                count["outcome_known"] += sum(type(outcome) is bool for outcome in outcomes)
                known_exec = all(type(c.get("executed")) is bool for c in phys)
                n_executed = sum(c.get("executed") is True for c in phys)
                n_moves = sum(c.get("executed") is True and c.get("name") == "move_to" for c in phys)
                if known_exec:
                    moves_per_request[min(n_moves, 6)] += 1
                    count["multi_executed"] += n_executed >= 2
                    count["repeated_moves"] += n_moves >= 2

                gs = mark.get("goal_states") or {}
                # Fix one goal throughout the request, including after it becomes satisfied.
                active = next((g for g in sorted(gs) if gs[g].get("satisfied") is False), None)
                prev = mark if _trace_snapshot(mark) else None
                deltas = []
                move_displacements = []
                for c in phys:
                    name = c.get("name")
                    if isinstance(name, str) and name:
                        capabilities[name] += 1
                        count["identity_known"] += 1
                    if type(c.get("executed")) is not bool:
                        missing["unknown_execution_status"] += 1
                        prev = None
                        continue
                    if not c["executed"]:
                        continue
                    count["executed"] += 1
                    post = posts.get(c["call_index"])
                    if not (_trace_snapshot(post) and name and post.get("capability") == name):
                        prev = None
                        missing["missing_or_invalid_matching_post_snapshot"] += 1
                        continue
                    count["post"] += 1
                    if prev is not None:
                        count["pre_post"] += 1
                        if name == "move_to":
                            move_displacements.append(math.dist(prev["eef"], post["eef"]))
                        before, after = _trace_distance(prev, active), _trace_distance(post, active)
                        if before and after and before[0] == after[0]:
                            deltas.append((before[0], before[1] - after[1]))
                            count["paired_same_unit_goal_distances"] += 1
                    prev = post
                if not known_exec or n_executed < 2:
                    continue
                if n_moves >= 2 and len(move_displacements) == n_moves:
                    count["repeat_displacements_known"] += 1
                    count["repeat_small_move"] += any(value < 0.005 for value in move_displacements)
                # Complete consecutive changes only. Normalized hinge progress is
                # meaningful, but never a displacement measured in centimetres.
                if len(deltas) != n_executed or len({unit for unit, _ in deltas}) != 1:
                    continue
                unit = deltas[0][0]
                values = [v for _, v in deltas]
                spreads[unit].append(_std(values))
                ranges[unit].append(max(values) - min(values))
                if unit == "m":
                    count["m_trace"] += 1
                    positive_seen = False
                    for delta in values:
                        if positive_seen and delta <= -0.01:
                            count["cancellation"] += 1
                            break
                        positive_seen |= delta >= 0.01
    return {
        "candidate_episodes": count["candidate_episodes"], "episodes_audited": count["episodes"],
        "episodes_with_hidden_object_audit": count["object_logs"],
        "hidden_object_audit_episode_coverage": _fraction(count["object_logs"], count["episodes"]),
        "requests_audited": count["requests"], "multi_call_requests": count["multi_call"],
        "multi_call_request_rate": _fraction(count["multi_call"], count["requests"]),
        "multi_physical_action_requests": count["multi_phys"],
        "multi_physical_action_request_rate": _fraction(count["multi_phys"], count["requests_with_action_class"]),
        "physical_calls_total": count["actions"], "executed_physical_calls": count["executed"],
        "physical_calls_with_exact_post_3d_state": count["post"],
        "post_state_call_coverage": _fraction(count["post"], count["executed"]),
        "call_index_monotonic_violations": missing["duplicate_missing_or_unordered_call_index_episode"],
        "subaction_capability_counts": dict(capabilities),
        "move_to_count_per_request_dist": {("6+" if k == 6 else str(k)): v for k, v in sorted(moves_per_request.items())},
        "multi_phys_mixed_success_fail_reqs": count["mixed"],
        "multi_phys_mixed_success_fail_rate": _fraction(count["mixed"], count["multi_with_outcomes"]),
        "multi_executed_requests": count["multi_executed"], "repeated_executed_move_to_requests": count["repeated_moves"],
        "redundant_sub_5mm_move_to_reqs": count["repeat_small_move"],
        "redundant_sub_5mm_move_to_rate": _fraction(count["repeat_small_move"], count["repeat_displacements_known"]),
        "multi_phys_with_goal_dist_trace": count["m_trace"], "pos_then_neg_1cm_cancellation_reqs": count["cancellation"],
        "pos_then_neg_1cm_cancellation_rate": _fraction(count["cancellation"], count["m_trace"]),
        "intra_request_goal_progress_std_m": _mmp90(spreads["m"]),
        "intra_request_goal_progress_range_m": _mmp90(ranges["m"]),
        "intra_request_goal_progress_std_normalized": _mmp90(spreads["normalized"]),
        "intra_request_goal_progress_range_normalized": _mmp90(ranges["normalized"]),
        "field_coverage": {"known_action_identity": count["identity_known"], "known_action_success": count["outcome_known"],
                           "executed_with_pre_and_post_3d_state": count["pre_post"],
                           "executed_with_paired_same_unit_goal_distance": count["paired_same_unit_goal_distances"]},
        "denominators": {"classified_requests": count["requests_with_action_class"],
                         "mixed_success": count["multi_with_outcomes"], "repeated_move_displacements": count["repeat_displacements_known"],
                         "meter_progress_cancellation": count["m_trace"]},
        "missing_or_invalid": dict(missing),
    }


# --------------------------------------------------------------------------- Proposed C1 / B2 Config Generation
def _build_proposed_configs(b1_bundle: dict[str, Any], workspace: Path, critic_dir: Path,
                            base_model_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build strictly symmetric non-frozen draft configs for C1 (GPU 0+1, Boot) and B2 (GPU 2+3, MC)
    from Wave-1 B1's real manifest config, containing ONLY valid fresh_run.DEFAULTS keys."""
    base_cfg = b1_bundle["config"]
    ws_str = str(workspace)
    common_spec_base = {
        **GC.resolve_gigpo_spec(base_cfg["gigpo_spec"]),
        "scope": "group",
        "anchor_include_perc_called": False,
        "agg_mode": "shrunk_loro",
    }

    def make_arm(run_slug: str, train_gpu: int, roll_egl: str, p_port: int, prx_port: int,
                 e_port: int, m_port: int, sam_port: int, molmo_port: int, step_mode: str) -> dict[str, Any]:
        c = copy.deepcopy(base_cfg)
        c["run_dir"] = f"{ws_str}/runs/{run_slug}"
        c["live_dir"] = f"{ws_str}/live/{run_slug}"
        c["raw_record_dir"] = f"{ws_str}/local/{run_slug}/raw"
        c["full_state_dir"] = f"{ws_str}/local/{run_slug}/fsdp"
        c["train_gpus"] = [train_gpu]
        c["async_checkpoint"] = False
        c["max_steps"] = 24
        c["save_steps"] = 12
        c["repo"] = str(REPO_ROOT)
        c["harness"] = str(REPO_ROOT / "harness")
        c["workspace"] = ws_str
        c["base_model"] = str(base_model_dir)
        c["critic_dir"] = str(critic_dir)
        c["continue_from"] = None
        c["solved_suffix_credit"] = False
        c["stratified_finish_sampling"] = True
        c["policy_port"] = p_port
        c["proxy_port"] = prx_port
        c["env_port"] = e_port
        c["master_port"] = m_port
        c["sam3_url"] = f"http://127.0.0.1:{sam_port}"
        c["molmo_url"] = f"http://127.0.0.1:{molmo_port}/v1"
        c["policy_workers"] = [f"http://127.0.0.1:{p_port}"]
        for node in c["nodes"].values():
            node.update(egl=roll_egl, policy_workers=c["policy_workers"], sam3_url=c["sam3_url"], molmo_url=c["molmo_url"])
            node.pop("raw_record_dir", None)  # each draft writes to its own top-level raw_record_dir
        c["gigpo_spec"] = {**common_spec_base, "step_mode": step_mode}
        return FR.normalize_config(c)

    # Left Pod (GPU 0 trainer + GPU 1 services: SAM3 8116, Molmo 8124)
    c1 = make_arm(
        "captain-4b-goal-2gpu-c1-v2boot",
        train_gpu=0, roll_egl="1",
        p_port=8500, prx_port=8512, e_port=8402, m_port=29641,
        sam_port=8116, molmo_port=8124,
        step_mode="boot",
    )
    # Right Pod (GPU 2 trainer + GPU 3 services: SAM3 8114, Molmo 8122)
    b2 = make_arm(
        "captain-4b-goal-2gpu-b2-v2mc",
        train_gpu=2, roll_egl="3",
        p_port=8700, prx_port=8712, e_port=8602, m_port=29642,
        sam_port=8114, molmo_port=8122,
        step_mode="mc",
    )
    check_pair(c1, b2)
    return c1, b2


# --------------------------------------------------------------------------- Markdown Report Builders
def _report_value(value: Any) -> str:
    """Format audit data for a Markdown cell. Preserve unmeasured values."""
    if value is None:
        return "未测"
    if isinstance(value, dict):
        return "，".join(f"{k}={_report_value(v)}" for k, v in value.items()) or "无记录"
    if isinstance(value, (tuple, list)):
        return "，".join(_report_value(v) for v in value) or "无记录"
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else "未测（非有限值）"
    return str(value)


def _report_table(headers, rows) -> str:
    def line(cells):
        return "| " + " | ".join(_report_value(v).replace("|", "\\|").replace("\n", " ") for v in cells) + " |"

    lines = [line(headers), line(["---"] * len(headers))]
    lines.extend(line(row) for row in rows)
    if len(lines) == 2:
        return "此项没有可展示的记录。"
    return "\n".join(lines)


def _report_comparison(series: dict, fields: dict) -> str:
    """Put the same metric from each run side by side."""
    return _report_table(
        ["指标", *series],
        ([label, *(data[key] for data in series.values())] for key, label in fields.items()),
    )


def _report_delta(after, before) -> str:
    if after is None or before is None:
        return "未测"
    return f"{after - before:+.6g}"


def _report_evidence(title, sections, interpretation, hypothesis) -> str:
    parts = [f"# {title}", "## 已验证事实", "以下为本次离线输入得到的观测。未测表示缺少记录、分母为零或无法估计。"]
    for heading, body in sections:
        parts.extend([f"### {heading}", body])
    parts.extend(["## 数据支持的推论", interpretation, "## 尚未验证的假设", hypothesis])
    return "\n\n".join(parts) + "\n"


def _render_report_01(scored_b1: dict[str, Any], het_b1_true: dict[str, Any], het_b1_false: dict[str, Any],
                      het_all_true: dict[str, Any], het_all_false: dict[str, Any]) -> str:
    fields = {
        "n_requests": "请求数", "n_anchors": "锚点数", "active_anchors_n_ge2": "至少含两个请求的锚点数",
        "multi_rollout_anchors_m_ge2": "至少含两条轨迹的锚点数", "req_singleton_frac_n1": "单请求桶中的请求占比",
        "req_m1_frac": "单轨迹桶中的请求占比", "anchor_m_counts": "按轨迹数 M 统计的桶数",
        "request_m_counts": "按轨迹数 M 统计的请求数", "cross_rollout_M_stats": "每桶独立轨迹数 M",
        "group_size_stats": "每桶请求数 N", "within_anchor_std_v_frozen": "固定 critic 桶内 V 标准差",
        "within_anchor_std_v_cocritic": "回放所用 critic 桶内 V 标准差", "within_anchor_utility_var": "桶内 utility 方差",
        "cross_action_coarse_coverage_m_ge2": "多轨迹桶中跨动作大类的比例",
        "cross_action_fine_coverage_m_ge2": "多轨迹桶中跨细类动作的比例",
        "key_state_m_ge2_coverage": "抓取、放置与终止状态的请求计数及跨轨迹覆盖率",
        "pure_perception_req_share": "纯感知请求占比", "pure_perception_abs_adv_share": "纯感知请求的绝对优势质量占比",
    }
    n = scored_b1["total_live_requests"]
    violations = scored_b1["causality_violations"]
    if n and violations == 0:
        timing = f"B1 的 {n} 个请求边界与先前请求累计的感知标志一致。"
    elif violations:
        timing = f"发现 {violations} 处历史感知标志不一致，须复核请求边界和工具调用对齐。"
    else:
        timing = "缺少足够的有效边界或违例计数，历史标志一致性待核实。"
    causal = _report_table(["B1 回放核对项", "实测值"], [
        ("有效请求边界", n), ("历史感知标志不一致数", violations),
        ("日志与回放优势的有效配对数", scored_b1["replay_vs_logged_adv_pairs"]),
        ("日志与回放优势的 Pearson 相关", scored_b1["replay_vs_logged_adv_pearson"]),
        ("无 response ID 的有效请求", scored_b1["requests_without_response_id"]),
        ("无可对齐优势、未计入回放相关的轨迹", scored_b1["episodes_without_keyed_advantage"]),
        ("未能对齐的终止事件", scored_b1["unresolved_finish_events"]),
        ("参考 critic 检查点轮次", scored_b1["reference_critic_step"]),
    ])
    snapshot_table = _report_table(["训练轮", "实际使用的历史 critic 轮次", "与训练前状态的对应关系"],
        ((step, snapshot, "前一轮快照" if snapshot == step - 1 else "最近可得的更早快照")
         for step, snapshot in scored_b1["critic_snapshot_by_round"].items()))
    sections = [("请求前历史标志", causal), ("B1 的 critic 回放来源", snapshot_table)]
    for label, keep, omit in (("B1", het_b1_true, het_b1_false), ("A、B3、B1 合并统计", het_all_true, het_all_false)):
        sections.append((label + " 的 Boot / shrunk_loro 对照", _report_comparison({"保留标志": keep, "移除标志": omit}, fields)))
    delta = _report_delta(het_b1_false["req_m1_frac"], het_b1_true["req_m1_frac"])
    dv = _report_delta(het_b1_false["within_anchor_std_v_frozen"]["mean"],
                       het_b1_true["within_anchor_std_v_frozen"]["mean"])
    return _report_evidence("0.1 历史感知标志与锚点覆盖", sections,
        f"{timing} 在 B1 上，移除标志后，单轨迹桶中的请求占比变化 {delta}，固定 critic 桶内标准差均值变化 {dv}（移除减保留）。",
        "历史上下文对决策价值的贡献、锚点合并对后续策略的影响仍待验证。开关取值留待联合审阅。")


def _render_report_02(fin_diag: dict[str, Any]) -> str:
    fields = {
        "total_episodes": "轨迹总数", "missed_finish_episodes": "漏报完成的轨迹数（episode 级）",
        "episode_termination_counts": "轨迹终止类型计数", "request_finish_type_counts": "请求级终止事件计数",
        "solved_requests_exported": "逐请求表行数", "accepted_finish_total": "被接受的终止请求数",
        "accepted_finish_neg_a_step_v1": "v1 的负步级优势数", "accepted_finish_neg_a_final_v1": "v1 的负最终优势数",
        "accepted_finish_neg_a_step_rate_v1": "v1 中被接受终止且步级优势为负的比例",
        "accepted_finish_outside_solved_suffix": "不在回放完成后缀内的被接受终止请求数",
        "accepted_finish_terminal_mc_residual": "终止请求的 MC 回报减去终端回报与本请求成本之和",
        "accepted_finish_neg_a_step_shrunk_loro": "移除感知标志并采用 shrunk_loro 的负步级优势数",
        "accepted_finish_neg_a_final_shrunk_loro": "同一候选的负最终优势数",
        "accepted_finish_A_step_stats_v1": "v1 被接受终止的步级优势分布",
        "accepted_finish_A_final_stats_v1": "v1 被接受终止的最终优势分布",
        "accepted_finish_imm_cost_stats": "被接受终止的即时成本", "accepted_finish_V_t_stats": "被接受终止的 V_t",
        "m2_neg_A_step_mean_V_t": "多轨迹锚点中负步级优势的 V_t 均值",
        "m2_pos_A_step_mean_V_t": "多轨迹锚点中非负步级优势的 V_t 均值",
    }
    triggers = fin_diag["hypothesis_trigger_counts_on_neg"]
    observed = fin_diag["accepted_finish_neg_a_step_v1"]
    mechanism = _report_table(["负例筛查条件（同一请求可命中多项）", "命中数"], triggers.items())
    samples = fin_diag["sample_negative_accepted_finish_rows"]
    cols = ["request_id", "phase", "request_finish_type", "episode_termination_type", "accepted_finish",
            "lingering_solved", "imm_cost", "V_t", "V_next_same_t", "same_t_drift_sum", "U_MC", "A_GAE", "U_boot",
            "anchor_M", "anchor_group_size", "n_accepted_in_anchor", "n_lingering_in_anchor", "anchor_baseline",
            "A_step", "A_macro", "A_final", "A_step_shrunk_loro_pfalse"]
    full_table = ("完整记录见 [逐请求 JSONL](02_solved_requests_table.jsonl)。以下列出摘要携带的 "
                  f"{len(samples)} 个负例，每行对应一个请求。")
    sections = [("请求与轨迹分别计数", _report_comparison({"B1": fin_diag}, fields)),
                ("候选机制的观测", mechanism),
                ("逐请求溯源", full_table + "\n\n" + _report_table(cols, ([r[c] for c in cols] for r in samples)))]
    return _report_evidence("0.2 被接受的终止请求为何可能得到负信用", sections,
        f"v1 共记录 {_report_value(observed)} 个负步级优势的被接受终止请求。筛查条件允许重叠。候选对照同时切换了锚点特征和聚合算子，两者各自的作用尚待拆分。",
        "终止时间边界、成本归属、GAE/MC 尺度、critic 校准与同桶中心化都是待核查的原因。出现负即时成本只记录其归属；判断是否错误需要对齐原始动作与成本事件。")


def _render_report_03(agg_pfalse_boot: dict[str, Any], agg_ptrue_boot: dict[str, Any], agg_pfalse_mc: dict[str, Any]) -> str:
    sections = []
    for label, agg in (("Boot，移除感知标志", agg_pfalse_boot), ("Boot，保留感知标志", agg_ptrue_boot),
                       ("MC，移除感知标志", agg_pfalse_mc)):
        modes = agg["modes"]
        distribution = {
            "A_step": "步级优势分布", "A_final": "最终优势分布", "mean_abs_A_step": "步级优势绝对值均值",
            "within_anchor_spearman_vs_req_equal_m_ge2": "多轨迹桶内相对 request_equal 的平均秩相关",
            "global_spearman_A_step_vs_req_equal": "步级优势的全局秩相关",
            "global_spearman_A_final_vs_req_equal": "最终优势的全局秩相关",
            "anchor_m_counts": "M=1/2/3/4 的桶数", "request_m_counts": "M=1/2/3/4 的请求数",
            "key_state_m_ge2_coverage": "关键状态的计数、单轨迹比例与跨轨迹覆盖率",
        }
        baselines = []
        for mode, replay in agg["_evals"].items():
            values = [r["anchor_baseline"] for r in replay["records"] if r["anchor_baseline"] is not None
                      and (mode not in ("raw_loro", "shrunk_loro") or r["anchor_M"] >= 2)]
            baselines.append((mode, _dist_summary(values)))
        checks = agg["invariant_checks"]
        table_name = f"03_baselines_{agg['step_mode']}_perc_{str(agg['include_perc_called']).lower()}.csv"
        blocks = [f"[逐请求基线与优势 CSV]({table_name})", _report_comparison(modes, distribution),
                  _report_table(["聚合方式", "按请求统计的原始基线（LORO 限 M≥2）"], baselines),
                  _report_table(["不变量核对项", "实测值（违例数或残差）"], checks.items()),
                  _report_table(["重复访问和方差", "实测值"], ((k, agg[k]) for k in (
                    "visit_count_distribution", "max_consecutive_revisit_distribution", "within_rollout_utility_variance",
                    "between_rollout_utility_variance", "between_rollout_variance_fraction",
                    "within_rollout_successive_visit_corr", "successive_visit_pairs")))]
        sections.append((label, "\n\n".join(blocks)))
    return _report_evidence("0.3 四种锚点聚合算子", sections,
        "M 计独立轨迹，N 计请求。M=1 时没有外部轨迹可比较。违反不变量的计数大于零需要逐项回查；零计数须结合实际参与比较的样本数解读。",
        "离线排序、外部基线和方差能否预测严格任务成功率，仍需在冻结配置后验证。")


def _render_report_04(het_true: dict[str, Any], het_false: dict[str, Any]) -> str:
    fields = {
        "n_requests": "请求数", "n_anchors": "锚点数", "req_singleton_frac_n1": "N=1 的请求占比",
        "req_m1_frac": "M=1 的请求占比", "anchor_m_counts": "每种 M 的锚点数", "request_m_counts": "每种 M 的请求数",
        "cross_rollout_M_stats": "桶内独立轨迹数 M", "group_size_stats": "桶内请求数 N",
        "within_anchor_std_v_cocritic": "回放 critic 的桶内 V 标准差",
        "within_anchor_std_v_frozen": "启动 critic 的桶内 V 标准差",
        "reference_critic_steps": "固定参考 critic 的实际检查点轮数",
        "within_anchor_std_v_reference": "固定参考检查点 critic 的桶内 V 标准差",
        "eef_target_dist_std_m": "末端到目标距离的桶内标准差（m）",
        "eef_target_dist_range_m": "末端到目标距离的桶内极差（m）",
        "object_pose_rms_spread_m": "目标物体位置相对桶质心的 RMS 距离（m）",
        "eef_pose_rms_spread_m": "末端位置相对桶质心的 RMS 距离（m）",
        "phase_consistency_rate": "阶段一致的桶占比", "held_substate_consistency_rate": "抓持状态一致的桶占比",
        "within_anchor_utility_std": "桶内 utility 标准差", "within_anchor_utility_var": "桶内 utility 方差",
        "multi_rollout_anchors_m_ge2": "跨轨迹比较的桶数",
        "cross_action_coarse_coverage_m_ge2": "含多种动作大类的多轨迹桶占比",
        "cross_action_fine_coverage_m_ge2": "含多种细粒度动作的多轨迹桶占比",
    }
    sections = [("锚点结构与状态离散度", _report_comparison({"保留感知标志": het_true, "移除感知标志": het_false}, fields))]
    for label, metrics in (("保留", het_true), ("移除", het_false)):
        counts = metrics["multi_anchor_action_counts"]
        values = metrics["multi_anchor_centered_utility_by_action"]
        sections.append((label + "感知标志时各动作相对桶均值的 utility",
            _report_table(["动作类型", "请求数", "中心化 utility 分布"],
                          ((k, counts[k], values[k]) for k in sorted(values)))))
    diff = _report_delta(het_false["cross_action_coarse_coverage_m_ge2"], het_true["cross_action_coarse_coverage_m_ge2"])
    return _report_evidence("0.4 锚点内的物理状态与跨动作覆盖率", sections,
        f"移除标志后，跨动作大类覆盖率变化 {diff}。距离和位置统计以具备相应字段的桶为样本，各分布中的 n 给出实际桶数。阶段本身参与建桶，阶段一致率不能替代几何一致性。",
        "物理上可互换所需的误差阈值与逐任务效果尚待确定。整体分位数不能定位哪一个任务或阶段造成了状态错配。")


def _render_report_05(t05: dict[str, Any]) -> str:
    g, m = t05["gae_summary"], t05["mc_summary"]
    phases = t05["per_phase_gae_mc"]
    corr_keys = ("gae_vs_mc_global_pearson", "gae_vs_mc_global_spearman", "gae_vs_mc_within_anchor_spearman_mean")
    order = ("1. 分别计算按请求的同一时刻 GAE 和折扣 MC return。\n"
             "2. 主对照的 Boot 在中心化前按 mc_blend 混合两者，MC 使用折扣回报。敏感性重算另含当轮分别标准化后混合、纯 GAE 与扣除当前状态价值后的 MC。\n"
             "3. 按锚点与所选聚合方式计算基线，先减去基线，再应用 norm；本组对照使用 norm=none。\n"
             "4. shrunk_loro 对跨轨迹差值乘 (M−1)/M，只有一条轨迹时 LORO 步级项置零。\n"
             "5. 处理终止后缀的宏观信用，再计算 A_final = A_macro + omega × A_step。\n"
             "6. 最终优势除以该次回放使用的 sigma；该缩放作用于合并后的优势。")
    sections = [("本次离线对照的计算顺序", order),
        ("GAE 和 MC 的尺度与结果相关性", _report_comparison({"GAE": g, "MC": m}, {
            "n": "有效请求数", "mean": "均值", "std": "标准差", "p5": "P5", "median": "中位数", "p95": "P95",
            "outcome_return_pearson": "与终端回报的 Pearson 相关", "host_success_pearson": "与环境成功的 Pearson 相关",
            "total_return_with_costs_pearson": "与包含请求成本的总回报的 Pearson 相关",
        }) + "\n\n" + _report_table(["GAE 与 MC 配对相关", "估计值"], ((k, t05[k]) for k in corr_keys))),
        ("分阶段的请求分布", _report_table(["阶段", "GAE", "MC"], ((k, d["gae"], d["mc"]) for k, d in phases.items())))]
    for title, key in (("五种 utility 形态（固定 shrunk_loro）", "five_utility_forms_shrunk_loro"),
                       ("Boot 与 MC 分别搭配四种聚合算子", "boot_mc_x_four_agg_grid")):
        forms = t05[key]
        fields = dict.fromkeys(k for vals in forms.values() for k in vals)
        sections.append((title, _report_table(["方案", *fields], ([k, *(v[f] for f in fields)] for k, v in forms.items()))))
    return _report_evidence("0.5 GAE、MC 与宏观及步级信用", sections,
        f"GAE 与 MC 的标准差之差为 {_report_delta(g['std'], m['std'])}。符号翻转率以相应事件子集为分母；"
        "micro_abs_share 衡量优势幅度占比。参数梯度还取决于样本权重、token 和模型导数。"
        "宏观、步级梯度范数及其占比的测量状态见 [梯度报告](06_gradient_stability_analysis.md)。",
        "GAE 与 MC 的排序一致性及幅度差能否解释在线收益、是否应调整 omega 或 utility 表达，仍待检验。")


def _render_report_06(t1_table: dict[str, Any], tier2: dict[str, Any]) -> str:
    rows, events, length_rows = [], [], []
    for name, results in t1_table.items():
        breakdown = results["event_credit_breakdown"]
        dist = results["scaled_advantage"]
        rows.append((name, dist, results["scaled_advantage_variance"], results["raw_advantage"],
                     results["pure_perception_requests"], results["pure_perception_request_share"], results["pure_perception_abs_mass_share"],
                     results["pure_perception_mean_signed_A"], results["grasp_separation_cohen_d"],
                     results["accepted_minus_lingering_mean_gap"], results["corr_req_idx_with_A_scaled"],
                     results["corr_req_idx_with_abs_A_scaled"]))
        events.extend((name, event, summary) for event, summary in breakdown.items())
        length_rows.append((name, results["corr_macro_with_micro"], results["completion_length_measured"],
                            results["completion_length_missing"], results["corr_completion_tokens_with_abs_A"],
                            results["credit_by_completion_tokens"]))
    sections = [("各方案在 B1 轨迹上的请求统计", _report_table(
        ["方案", "缩放后优势", "缩放后优势方差", "原始优势", "纯感知请求数", "纯感知请求占比", "纯感知绝对优势质量占比", "纯感知有符号均值",
         "抓取信用标准化均值差", "接受终止减完成后停留的优势均值差", "请求序号与优势相关", "请求序号与绝对优势相关"], rows)),
        ("请求长度与宏观及步级信用", _report_table(
            ["方案", "宏观与步级优势相关", "有 token 长度的请求", "缺失长度的请求", "token 长度与绝对优势相关", "按 token 长度分组的优势分布"],
            length_rows)),
        ("各方案的事件分布", "抓取成败根据下一条状态记录中的同目标抓持或抬升情况分类，是请求级运动学代理。\n\n"
         + _report_table(["方案", "事件类别", "优势分布"], events))]
    metadata = [(k, v) for k, v in tier2.items() if k not in ("schemes", "sampled_groups")]
    if tier2["executed"]:
        grad = tier2["schemes"]
        fields = dict.fromkeys(k for result in grad.values() for k in result)
        gradient_table = _report_table(["方案", *fields], ([k, *(v[f] for f in fields)] for k, v in grad.items()))
        grad_note = ("下表在同一份 B1 归档请求上用各方案重算任务策略梯度，KL 和代码损失项未计入。"
                     "micro_gradient_norm_share 为步级梯度范数除以步级与宏观两项范数之和。")
        sections.append(("梯度草图的归档样本", _report_table(["采样轮", "起点组", "归档请求数"],
            ((g["step"], g["start_group"], len(g["selected_requests"])) for g in tier2["sampled_groups"]))
            + "\n\n每个请求的轨迹 ID、请求序号、抽样权重和 token 分母见 [运行摘要](summary.json)。"))
    else:
        gradient_table = ""
        grad_note = f"本次无梯度估计。记录的原因是 {_report_value(tier2['reason'])}。"
    sections.append(("Tier 2 离线梯度诊断", "\n\n".join(s for s in
                    (grad_note, _report_table(["执行记录", "值"], metadata), gradient_table) if s)))
    return _report_evidence("0.6 事件信用、感知占比与梯度稳定性", sections,
        "事件分离度和接受终止与停留的均值差均为描述性估计。可在相同事件、相同样本上比较方向和幅度。"
        "感知优势占比与请求占比接近也无法单独排除时间泄漏。",
        "梯度噪声尺度和范数对在线稳定性、严格成功率的预测价值仍待验证。")


def _render_report_07(sub_audit: dict[str, Any]) -> str:
    labels = {
        "episodes_audited": "已审计轨迹数", "episodes_with_hidden_object_audit": "具有隐藏快照的轨迹数",
        "hidden_object_audit_episode_coverage": "轨迹隐藏快照覆盖率", "requests_audited": "审计请求数",
        "multi_call_requests": "多工具调用请求数", "multi_call_request_rate": "多工具调用请求比例",
        "multi_physical_action_requests": "多物理动作请求数", "multi_physical_action_request_rate": "多物理动作请求比例",
        "physical_calls_total": "物理调用总数", "executed_physical_calls": "已执行的物理调用数",
        "physical_calls_with_exact_post_3d_state": "有对应调用后三维状态的已执行物理调用数",
        "post_state_call_coverage": "调用后状态覆盖率", "call_index_monotonic_violations": "调用序号缺失、重复或乱序的轨迹数",
        "subaction_capability_counts": "各物理动作调用数", "move_to_count_per_request_dist": "请求内 move_to 次数分布",
        "multi_phys_mixed_success_fail_reqs": "同一请求既有成功又有失败的数量",
        "multi_phys_mixed_success_fail_rate": "有可比成败记录的请求中的混合成败比例",
        "redundant_sub_5mm_move_to_reqs": "重复 move_to 且出现小于 5 mm 位移的请求数",
        "redundant_sub_5mm_move_to_rate": "位移可测的重复 move_to 请求中出现小于 5 mm 位移的比例",
        "multi_phys_with_goal_dist_trace": "可评估先正后负位移的请求数",
        "pos_then_neg_1cm_cancellation_reqs": "先前进至少 1 cm 后回退至少 1 cm 的请求数",
        "pos_then_neg_1cm_cancellation_rate": "可评估请求中的先正后负比例",
        "intra_request_goal_progress_std_m": "请求内目标进展标准差（m）",
        "intra_request_goal_progress_range_m": "请求内目标进展极差（m）",
        "candidate_episodes": "候选轨迹数", "multi_executed_requests": "多项物理动作实际执行的请求数",
        "repeated_executed_move_to_requests": "重复执行 move_to 的请求数",
        "intra_request_goal_progress_std_normalized": "请求内目标进展标准差（归一化单位）",
        "intra_request_goal_progress_range_normalized": "请求内目标进展极差（归一化单位）",
        "field_coverage": "动作身份、成败与成对状态的可用记录数",
        "denominators": "各条件比例的实际分母", "missing_or_invalid": "缺失或无效记录分类计数",
    }
    blocks = [("运动学执行记录", _report_table(["指标", "实测值"], ((labels.get(k, k), v) for k, v in sub_audit.items())))]
    evaluated = sub_audit["multi_phys_with_goal_dist_trace"]
    cancelled = sub_audit["pos_then_neg_1cm_cancellation_reqs"]
    if evaluated:
        progress = f"有 {evaluated} 个请求可评估目标距离的先后变化，其中 {cancelled} 个满足先正后负阈值。"
    else:
        progress = "缺少可解释进展抵消率的分母或事件数。"
    return _report_evidence("0.7 请求内子动作的运动学记录", blocks,
        progress + " 小位移或重复执行本身不足以说明动作冗余；对中间动作作用的判读需要同时检查顺序、状态与执行结果。",
        "子动作之间的进展差异能否帮助改进请求级归因，仍需独立验证。")


# --------------------------------------------------------------------------- Main Orchestration
def _source_patch(repo: Path) -> bytes:
    """Snapshot final working-tree contents relative to HEAD, including new source files."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo)

    parts = [git("diff", "--binary", "HEAD", "--")]
    for path in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if path:
            diff = subprocess.run(["git", "diff", "--no-index", "--binary", "--", "/dev/null", os.fsdecode(path)],
                                  cwd=repo, stdout=subprocess.PIPE)
            if diff.returncode != 1:
                diff.check_returncode()
            parts.append(diff.stdout)
    return b"".join(parts)


def _write_json(path: Path, value) -> None:
    # Empty distributions are represented as JSON null, including for strict downstream readers.
    def finite(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        if isinstance(obj, dict):
            return {k: finite(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [finite(v) for v in obj]
        return obj
    path.write_text(json.dumps(finite(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 0 Offline Audit & Algorithm Preparation for PA-GiGPO v2")
    ap.add_argument("--workspace", type=Path,
                    default=os.environ.get("CAPTAIN_WORKSPACE"), required="CAPTAIN_WORKSPACE" not in os.environ)
    ap.add_argument("--nfs-workspace", type=Path,
                    default=os.environ.get("CAPTAIN_NFS_WORKSPACE"))
    ap.add_argument("--run-a", default="captain-4b-goal-2gpu-base")
    ap.add_argument("--run-b3", default="captain-4b-goal-2gpu-m1only")
    ap.add_argument("--run-b1", default="captain-4b-goal-2gpu-pagigpo")
    ap.add_argument("--max-step", type=int, default=24)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="New output directory (default: runs/phase1_step0_audit under the NFS workspace, or the workspace)")
    ap.add_argument("--gradient-gpu", type=int, default=None,
                    help="Optional clean GPU index in {0, 1, 2, 3} for read-only Tier-2 Appendix H gradient diagnostics")
    ap.add_argument("--gradient-max-groups", type=int, default=8)
    args = ap.parse_args()

    if args.gradient_gpu is not None and args.gradient_gpu not in ALLOWED_GPUS:
        raise SystemExit(f"Hardware redline: --gradient-gpu must be in {sorted(ALLOWED_GPUS)} (GPU 4-7 strictly forbidden)")

    roots = list(dict.fromkeys(p.resolve() for p in (args.workspace, args.nfs_workspace) if p is not None))
    target = args.out_dir or (args.nfs_workspace or args.workspace) / "runs" / "phase1_step0_audit"
    target = target.resolve()
    if target.exists():
        ap.error(f"{target} already exists; supply --out-dir for a new audit")
    if target.is_relative_to(REPO_ROOT):
        ap.error("put audit output outside the source tree captured by git_diff.patch")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".phase1-audit-") as stage:
        out_dir = Path(stage) / "reports"
        out_dir.mkdir()
        _run_audit(args, roots, out_dir, target)
        out_dir.rename(target)
    print(f"[step0] audit available for review: {target}", flush=True)


def _wave1_credit_specs(a, b3, b1):
    """Resolve the archived arms before labeling any counterfactual as Wave 1."""
    if a.get("gigpo_spec") is not None:
        raise AuditDataError("Arm A manifest enables GiGPO; it is not the official baseline")
    specs = {}
    for arm, cfg in (("B3", b3), ("B1", b1)):
        spec = GC.resolve_gigpo_spec(cfg["gigpo_spec"])
        if not (cfg.get("stratified_finish_sampling") and not cfg["solved_suffix_credit"] and spec["decouple_solved_suffix"]):
            raise AuditDataError(f"Arm {arm}: expected the Wave 1 decoupled finish and stratified sampling configuration")
        specs[arm] = spec
    if specs["B3"]["omega"] != 0:
        raise AuditDataError("Arm B3 manifest has nonzero omega; its credit scheme is not M1-only")
    expected = {"step_mode": "boot", "scope": "group", "norm": "none", "agg_mode": "request_equal",
                "anchor_include_perc_called": True}
    mismatch = {k: specs["B1"][k] for k, v in expected.items() if specs["B1"][k] != v}
    if mismatch or specs["B1"]["omega"] == 0:
        raise AuditDataError(f"Arm B1 cannot reproduce the group-scoped v1 comparator: {mismatch}, omega={specs['B1']['omega']}")
    # Official credit has no MC component. Use B1's discount only for the auxiliary MC column.
    return {"A": {"solved_suffix_credit": a["solved_suffix_credit"], "gamma": specs["B1"]["gamma"]}, **specs}


def _run_audit(args, roots, out_dir, target):
    t_start = time.time()
    # 1. Load Wave-1 run bundles (strictly checking completeness)
    bundle_a = _load_run_bundle("Arm_A", args.run_a, roots, args.max_step)
    bundle_b3 = _load_run_bundle("Arm_B3", args.run_b3, roots, args.max_step)
    bundle_b1 = _load_run_bundle("Arm_B1", args.run_b1, roots, args.max_step)
    bundles = [bundle_a, bundle_b3, bundle_b1]
    historical_specs = _wave1_credit_specs(*(b["config"] for b in bundles))
    for b in bundles:
        print(
            f"[step0] loaded {b['label']} ({b['run_name']}): rollouts={len(b['rollouts'])}, "
            f"resolved_episodes={b['resolved_episode_count']}, missing={len(b['missing_episodes'])}, "
            f"raw_samples={b['raw_sample_count']}",
            flush=True,
        )
        if not b["credit_episode_counts"]["eligible"]:
            raise AuditDataError(f"[{b['label']}] no trainable episodes for credit replay")

    critics = [_resolve_critic_dir(b, roots) for b in bundles]
    scored_a, scored_b3, scored_b1 = [
        _score_bundle_chronological(bundle, critic) for bundle, critic in zip(bundles, critics)
    ]
    b1_spec = historical_specs["B1"]
    scored_b1["gigpo_spec"] = b1_spec
    print(
        f"[step0] historical critic snapshots scored: B1 live_reqs={scored_b1['total_live_requests']}, "
        f"causality_violations={scored_b1['causality_violations']}, "
        f"replay_vs_logged_adv_r={_fmt(scored_b1['replay_vs_logged_adv_pearson'])}",
        flush=True,
    )

    # Build a pooled 3-arm scored view for Task 0.1 robustness check (offsetting step keys by arm)
    pooled_steps: dict[int, dict[str, Any]] = {}
    for arm_off, sc in ((0, scored_a), (1000, scored_b3), (2000, scored_b1)):
        for st_k, st_v in sc["steps"].items():
            pooled_steps[arm_off + st_k] = st_v
    scored_pooled = {**scored_b1, "label": "Pooled_Wave1_A_B3_B1", "steps": pooled_steps}

    # 3. Run Task 0.3 & Task 0.1/0.4 core evaluations
    agg_pfalse_boot = _analyze_four_way_aggregation(scored_b1, include_perc=False, step_mode="boot", table_path=out_dir / "03_baselines_boot_perc_false.csv")
    agg_ptrue_boot = _analyze_four_way_aggregation(scored_b1, include_perc=True, step_mode="boot", table_path=out_dir / "03_baselines_boot_perc_true.csv")
    agg_pfalse_mc = _analyze_four_way_aggregation(scored_b1, include_perc=False, step_mode="mc", table_path=out_dir / "03_baselines_mc_perc_false.csv")

    eval_v1 = agg_ptrue_boot["_evals"]["request_equal"]
    eval_shrunk_ptrue = agg_ptrue_boot["_evals"]["shrunk_loro"]
    eval_shrunk_pfalse = agg_pfalse_boot["_evals"]["shrunk_loro"]

    het_b1_true = _anchor_heterogeneity_stats(eval_shrunk_ptrue)
    het_b1_false = _anchor_heterogeneity_stats(eval_shrunk_pfalse)

    spec_shrunk_true = {**b1_spec, "agg_mode": "shrunk_loro"}
    het_all_true = _anchor_heterogeneity_stats(_evaluate_credit_scheme(scored_pooled, "gigpo", spec_shrunk_true))
    het_all_false = _anchor_heterogeneity_stats(
        _evaluate_credit_scheme(scored_pooled, "gigpo", {**spec_shrunk_true, "anchor_include_perc_called": False})
    )

    # 4. Task 0.2: Accepted Finish Diagnosis + Export full solved table
    fin_diag = _analyze_finish_credit(scored_b1, eval_v1, eval_shrunk_pfalse, out_dir)

    # 5. Task 0.5: GAE/MC Compatibility & Macro/Micro
    t05_res = _analyze_task05(scored_b1, include_perc=False)

    # 6. Task 0.6: Tier 1 + Optional Read-Only Single-GPU Tier 2 Gradient Diagnostics
    eval_official = _evaluate_credit_scheme(scored_b1, "official_captain", historical_specs["A"])
    eval_m1_only = _evaluate_credit_scheme(scored_b1, "gigpo", historical_specs["B3"])
    schemes_for_t06: dict[str, dict[str, Any]] = {
        "official_captain": eval_official,
        "m1_only_b3": eval_m1_only,
        "pa_gigpo_v1_b1": eval_v1,
        "v2_boot_req_equal_pfalse": agg_pfalse_boot["_evals"]["request_equal"],
        "v2_boot_rollout_equal_pfalse": agg_pfalse_boot["_evals"]["rollout_equal"],
        "v2_boot_raw_loro_pfalse": agg_pfalse_boot["_evals"]["raw_loro"],
        "v2_boot_shrunk_loro_pfalse": agg_pfalse_boot["_evals"]["shrunk_loro"],
        "v2_boot_shrunk_loro_ptrue": eval_shrunk_ptrue,
        "v2_mc_req_equal_pfalse": agg_pfalse_mc["_evals"]["request_equal"],
        "v2_mc_rollout_equal_pfalse": agg_pfalse_mc["_evals"]["rollout_equal"],
        "v2_mc_raw_loro_pfalse": agg_pfalse_mc["_evals"]["raw_loro"],
        "v2_mc_shrunk_loro_pfalse": agg_pfalse_mc["_evals"]["shrunk_loro"],
    }
    tier1_table = {k: _tier1_stability_metrics(ev) for k, ev in schemes_for_t06.items()}

    model_dirs = [_resolve_base_model(b["config"], roots).resolve() for b in bundles]
    model_identities = {path: _model_identity_sha256(path) for path in dict.fromkeys(model_dirs)}
    if len({m["combined_shards_sha256"] for m in model_identities.values()}) != 1:
        raise AuditDataError("Wave 1 arms reference different starting policy weights")
    base_model_dir = model_dirs[2]
    base_model_identity = model_identities[base_model_dir]
    tier2_res = _tier2_gradient_diagnostics(
        scored_b1, schemes_for_t06, base_model_dir, bundle_b1["config"], args.gradient_gpu, args.gradient_max_groups
    )

    # 7. Task 0.7: Pure Kinematic Sub-action Trace Audit
    sub_audit = _audit_kinematic_subaction_traces(bundles)

    # 8. Write all 7 Markdown reports (both Coauthor_1 & Coauthor_2 naming conventions, with YAML front-matter)
    written_files: list[str] = []
    written_files += _write_md_with_alias(
        out_dir, "01_anchor_causality_audit.md", "01_perc_called_audit.md",
        "Task 0.1: Anchor perc_called Causality & Offline Ablation Audit",
        "Code-level temporal timing checks and Wave-1 comparison of anchor_include_perc_called True vs False.",
        ["PA-GiGPO", "Anchor", "Causality", "perc_called"],
        _render_report_01(scored_b1, het_b1_true, het_b1_false, het_all_true, het_all_false),
    )
    written_files += _write_md_with_alias(
        out_dir, "02_finish_credit_diagnosis.md", None,
        "Task 0.2: Accepted Finish Negative Micro Advantage Forensic Diagnosis",
        "Per-request diagnosis of all solved-phase requests and diagnostics for candidate explanations for negative Accepted Finish micro credit.",
        ["PA-GiGPO", "Termination Credit", "Accepted Finish", "Solved Suffix"],
        _render_report_02(fin_diag),
    )
    written_files += _write_md_with_alias(
        out_dir, "03_anchor_aggregation_comparison.md", None,
        "Task 0.3: Four-Way Rollout-Level Anchor Baseline Aggregation Comparison",
        "Empirical and mathematical comparison of request_equal, rollout_equal, raw_loro, and shrunk_loro within G=4 start groups.",
        ["PA-GiGPO", "LORO", "Shrinkage", "Anchor Aggregation"],
        _render_report_03(agg_pfalse_boot, agg_ptrue_boot, agg_pfalse_mc),
    )
    written_files += _write_md_with_alias(
        out_dir, "04_anchor_quality_analysis.md", "04_anchor_quality_and_cross_action.md",
        "Task 0.4: Physical Anchor State Heterogeneity & Cross-Action Coverage Analysis",
        "Decoupled evaluation of within-anchor value spread, 3D pose spread, phase consistency, and cross-action comparability.",
        ["PA-GiGPO", "Anchor Heterogeneity", "Cross-Action Coverage"],
        _render_report_04(het_b1_true, het_b1_false),
    )
    written_files += _write_md_with_alias(
        out_dir, "05_macro_micro_gae_mc_analysis.md", "05_utility_compatibility_and_macro_micro.md",
        "Task 0.5: GAE/MC Utility Compatibility & Macro/Micro Credit Joint Analysis",
        "Scale/semantic compatibility audit between Same-t Critic GAE and discounted MC returns, 5 utility forms, and 8-cell Boot/MC x Aggregation matrix.",
        ["PA-GiGPO", "Critic Bootstrapping", "Monte Carlo", "Macro Micro Credit"],
        _render_report_05(t05_res),
    )
    written_files += _write_md_with_alias(
        out_dir, "06_gradient_stability_analysis.md", "06_stability_and_gradient_diagnostics.md",
        "Task 0.6: Gradient Stability & Pure Perception Credit Leakage Diagnostics",
        "Tier-1 zero-GPU event separation and CaPtain §4.5 perception mass share, and optional projected policy-gradient diagnostics.",
        ["PA-GiGPO", "Gradient Noise Scale", "Perception Leakage", "Stability"],
        _render_report_06(tier1_table, tier2_res),
    )
    written_files += _write_md_with_alias(
        out_dir, "07_subaction_trace_audit.md", "07_kinematic_subaction_trace_audit.md",
        "Task 0.7: Pure Kinematic Sub-Action Execution Trace Completeness Audit",
        "Read-only audit of intra-request multi-action kinematic traces, progress cancellation, and repeated move_to calls.",
        ["PA-GiGPO", "Kinematic Trace", "Multi-Action Request"],
        _render_report_07(sub_audit),
    )

    # 9. Proposed (NON-FROZEN) C1 and B2 configs + Git Diff + Manifest + Summary
    prop_c1, prop_b2 = _build_proposed_configs(bundle_b1, args.workspace, critics[2], base_model_dir)
    (out_dir / "proposed_config_c1.json").write_text(json.dumps(prop_c1, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "proposed_config_b2.json").write_text(json.dumps(prop_b2, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    harness = REPO_ROOT / "harness"
    harness_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=harness, text=True).strip()
    harness_patch = _source_patch(harness)
    if harness_patch:
        (out_dir / "harness_git_diff.patch").write_bytes(harness_patch)
    patch = _source_patch(REPO_ROOT)
    (out_dir / "git_diff.patch").write_bytes(patch)
    # Strip _evals from agg dicts before JSON dump
    for d in (agg_pfalse_boot, agg_ptrue_boot, agg_pfalse_mc):
        d.pop("_evals", None)

    manifest_out = {
        "schema": "phase1-step0-audit-manifest/v1",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "step_status": "OFFLINE_ANALYSIS_GENERATED_FOR_REVIEW",
        "step_1_training_locked": True,
        "git_commit_sha": git_sha,
        "harness_commit_sha": harness_sha,
        "harness_diff_sha256": hashlib.sha256(harness_patch).hexdigest() if harness_patch else None,
        "git_dirty": bool(patch),
        "git_diff_sha256": hashlib.sha256(patch).hexdigest(),
        "base_model_identity": base_model_identity,
        "resolved_wave1_credit_parameters": historical_specs,
        "analysis_rounds": [1, args.max_step],
        "critic_method": "Read-only historical snapshots. Round t uses the latest saved s < t. Only s=t-1 reproduces the immediately preceding weights.",
        "critic_by_arm": {
            sc["label"]: {"path": str(cd), "snapshot_by_round": sc["critic_snapshot_by_round"],
                          "reference_step": sc["reference_critic_step"],
                          "unresolved_finish_events": sc["unresolved_finish_events"],
                          "requests_without_response_id": sc["requests_without_response_id"],
                          "episodes_without_keyed_advantage": sc["episodes_without_keyed_advantage"],
                          "file_sha256": {p.name: _sha256_file(p) for p in cd.iterdir()
                                          if p.name in ("feature_spec.json", *PC.CRITIC_FILES, "cocritic_warm.pt")}}
            for cd, sc in zip(critics, (scored_a, scored_b3, scored_b1))
        },
        "objective_difference": {"gigpo_spec.step_mode": ["boot", "mc"]},
        "proposed_configs": {name: {"sha256": _sha256_file(out_dir / name), "config": cfg}
                             for name, cfg in (("proposed_config_c1.json", prop_c1), ("proposed_config_b2.json", prop_b2))},
        "data_sources": {
            b["label"]: {
                "run_name": b["run_name"],
                "primary_dir": b["primary_dir"],
                "source_manifest_sha256": _sha256_file(Path(b["manifest_file"])),
                "metrics_sha256": _sha256_file(Path(b["metrics_file"])),
                "source_config": b["config"],
                "base_model_shards_sha256": model_identities[model_path]["combined_shards_sha256"],
                "rollouts_file": b["rollouts_file"],
                "rollouts_sha256": b["rollouts_sha256"],
                "steps_analyzed": [s for s in b["steps_present_all"] if s <= args.max_step],
                "extra_steps_excluded": b["extra_steps_excluded"],
                "n_rollouts_in_scope": len(b["rollouts"]),
                "credit_episode_counts": b["credit_episode_counts"],
                "resolved_episode_count": b["resolved_episode_count"],
                "missing_episode_count": len(b["missing_episodes"]),
                "raw_sample_count": b["raw_sample_count"],
                "rollout_sids": [str(r.get("sid")) for r in b["rollouts"]],
                "checkpoints": b["checkpoints"],
            }
            for b, model_path in zip(bundles, model_dirs)
        },
        "algorithm_exact_operation_order": [
            f"1. Latest archived CoCritic preceding each round scores both states at fixed t; request_advantages uses the manifest gae_lambda and discounted_step_returns computes U_MC (B1 gamma={b1_spec['gamma']}).",
            f"2. Step utility formed before centering: boot => (1 - mc_blend)*A_GAE + mc_blend*U_MC (B1 mc_blend={b1_spec['mc_blend']}); mc => U_MC.",
            "3. Within-anchor normalization: norm='none' => denom = 1.0 (no separate Micro variance rescaling).",
            "4. Scope='group' (G=4 same task & initial seed): baseline computed by agg_mode in {request_equal, rollout_equal, raw_loro, shrunk_loro}; centered (u - baseline) / denom.",
            "5. Sample-size shrinkage (shrunk_loro only): multiplied by (M - 1) / M for M >= 2 independent rollouts; M = 1 strictly degenerates to A_step = 0.0 (no critic singleton leakage).",
            f"6. Solved-suffix decoupling (M1) and fusion: combined = A_macro + omega * A_step (B1 omega={b1_spec['omega']}); no Finish Floor.",
            "7. Batch scaling: keyed = combined / sigma, where sigma is EMA (0.9) of prior steps' std(combined); Stratified Horvitz-Thompson request sampling preserves unbiased expectation.",
        ],
        "open_decisions_requiring_leader_approval": [
            "1. anchor_include_perc_called: True (v1) vs False (candidate)",
            "2. agg_mode: request_equal vs rollout_equal vs raw_loro vs shrunk_loro",
            "3. Accepted Finish utility root-cause fix: LORO M=1 zeroing alone vs exempting pure finish() from post_success_req vs Return-aligned Q_boot = V_t + A_GAE",
            f"4. Step Utility alignment and omega (historical B1 omega={b1_spec['omega']}).",
            "5. Freezing proposed_config_c1.json & proposed_config_b2.json into frozen_config_c1.json & frozen_config_b2.json to unlock Step 1",
        ],
    }
    _write_json(out_dir / "manifest.json", manifest_out)

    summary_out = {
        "status": "OFFLINE_ANALYSIS_GENERATED_FOR_REVIEW",
        "wall_time_s": round(time.time() - t_start, 1),
        "deliverables_dir": str(target),
        "written_markdown_reports": written_files,
        "task_0_1_perc_called": {
            "causality_violations": scored_b1["causality_violations"],
            "b1_perc_true": het_b1_true,
            "b1_perc_false": het_b1_false,
            "pooled_perc_true_m1_frac": het_all_true["req_m1_frac"],
            "pooled_perc_false_m1_frac": het_all_false["req_m1_frac"],
        },
        "task_0_2_finish_diagnosis": {k: v for k, v in fin_diag.items() if k != "sample_negative_accepted_finish_rows"},
        "task_0_3_four_way_aggregation": {
            "perc_false_boot": agg_pfalse_boot,
            "perc_true_boot": agg_ptrue_boot,
            "perc_false_mc": agg_pfalse_mc,
        },
        "task_0_4_anchor_heterogeneity": {
            "perc_true": het_b1_true,
            "perc_false": het_b1_false,
        },
        "task_0_5_gae_mc_macro_micro": t05_res,
        "task_0_6_stability_and_gradients": {
            "tier1": tier1_table,
            "tier2": tier2_res,
        },
        "task_0_7_kinematic_subaction_trace": sub_audit,
        "all_configuration_differences_including_layout": {
            k: (prop_c1.get(k), prop_b2.get(k))
            for k in sorted(set(prop_c1) | set(prop_b2))
            if prop_c1.get(k) != prop_b2.get(k)
        },
    }
    _write_json(out_dir / "summary.json", summary_out)


if __name__ == "__main__":
    main()
