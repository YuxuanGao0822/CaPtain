"""PA-GiGPO: Phase-Anchored & Critic-Bootstrapped Group-in-Group Policy Optimization for Embodied Agents.

Adapts GiGPO ("Group-in-Group Policy Optimization for LLM Agent Training", Feng et al., arXiv:2505.10978) to continuous
3D robotic Code-as-Policy RL on top of CaPtain's asymmetric simulator critic, while fixing the solved-suffix termination
credit conflict:

1. Privileged Physical Anchor Grouping G^S(s_tilde):
   Continuous 3D states never collide bitwise across trajectories, so each live request state s_{i,t} is mapped (on the
   learner side only; never shown to the policy) to a discrete manipulation anchor
       s_tilde = (scope_key, active_goal, phase, grip_closed, perc_called, prog_bin, *extra)
   gathering matches both across rollouts of the start group (or task batch) AND across repeated steps within the same
   trajectory (suppressing observation/perception loops and stagnant retries). ``extra_anchor_fn`` reserves a zero-refactor
   extension hook for Phase-2 force/tactile contact-mode anchors.

2. Critic-Bootstrapped & Discounted Step Utility U_{i,t}:
   Pure sparse Monte-Carlo returns R_t = gamma^{T-t} R_i (step_mode="mc") still assign <= 0 to a strong early grasp in a
   trajectory that later fails. ``step_mode="boot"`` blends same-t critic GAE progress with gamma-discounted MC return:
       U_{i,t} = (1 - mc_blend) * A^GAE_{i,t} + mc_blend * U^mc_{i,t}
   Evaluating U_{i,t} relative to peers in the same anchor group G^S(s_tilde) rescues good sub-skills in failed episodes
   (without within-bin V(s) bias) while ranking loop breakouts strictly above earlier stagnant turns.

3. Decoupled Solved-Suffix & Termination Credit (decouple_solved_suffix=True):
   Separates physical-solving credit (pre-all_sat) from post-all_sat termination credit so that:
     - accepted finish() on a solved state receives the group-relative episode term and its relative step credit;
     - lingering non-finish turns on an already-solved state get m_ep = 0 (no positive free-ride from A^E) and keep their
       negative step/delay penalty;
     - on missed-finish episodes, pre-success solver turns use uncorrupted physical return (1.0 + pre_costs) while
       post-success lingering turns absorb the missed-finish negative credit.

4. Unbiased Stratified Termination Request Sampling (stratified_select_indices):
   Horvitz-Thompson exact inclusion weighting ensuring termination-critical requests (finish() attempts incl. gate-rejected
   ones and the final eligible request) are selected with probability 1.0 when max_training_requests > 0.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

GIGPO_STEP_MODES = ("boot", "mc", "gae")
GIGPO_NORMS = ("none", "std")
GIGPO_SCOPES = ("group", "task")
GIGPO_SINGLETONS = ("critic", "zero")
GIGPO_AGG_MODES = ("request_equal", "rollout_equal", "raw_loro", "shrunk_loro")

DEFAULT_GIGPO_SPEC: dict[str, Any] = {
    "omega": 1.0,
    "gamma": 0.95,
    "step_mode": "boot",
    "mc_blend": 0.5,
    "norm": "none",
    "scope": "group",
    "singleton": "critic",
    "decouple_solved_suffix": True,
    "anchor_include_perc_called": True,
    "agg_mode": "request_equal",
}


def gigpo_spec_error(spec: Any) -> str | None:
    """Validate a parsed gigpo_spec dict; returns an error message or None when valid."""
    if not isinstance(spec, dict) or not spec:
        return "gigpo_spec must be a non-empty JSON object"
    unknown = set(spec) - set(DEFAULT_GIGPO_SPEC)
    if unknown:
        return f"gigpo_spec unknown keys: {sorted(unknown)}"
    cfg = dict(DEFAULT_GIGPO_SPEC, **spec)
    if type(cfg["omega"]) not in (int, float) or not math.isfinite(cfg["omega"]) or cfg["omega"] < 0.0:
        return "gigpo_spec omega must be a finite number >= 0"
    if type(cfg["gamma"]) not in (int, float) or not math.isfinite(cfg["gamma"]) or not (0.0 < float(cfg["gamma"]) <= 1.0):
        return "gigpo_spec gamma must be in (0, 1]"
    if cfg["step_mode"] not in GIGPO_STEP_MODES:
        return f"gigpo_spec step_mode must be one of {GIGPO_STEP_MODES}"
    if type(cfg["mc_blend"]) not in (int, float) or not math.isfinite(cfg["mc_blend"]) or not (0.0 <= float(cfg["mc_blend"]) <= 1.0):
        return "gigpo_spec mc_blend must be in [0, 1]"
    if cfg["norm"] not in GIGPO_NORMS:
        return f"gigpo_spec norm must be one of {GIGPO_NORMS}"
    if cfg["scope"] not in GIGPO_SCOPES:
        return f"gigpo_spec scope must be one of {GIGPO_SCOPES}"
    if cfg["singleton"] not in GIGPO_SINGLETONS:
        return f"gigpo_spec singleton must be one of {GIGPO_SINGLETONS}"
    if type(cfg["decouple_solved_suffix"]) is not bool:
        return "gigpo_spec decouple_solved_suffix must be a boolean"
    if type(cfg["anchor_include_perc_called"]) is not bool:
        return "gigpo_spec anchor_include_perc_called must be a boolean"
    if cfg["agg_mode"] not in GIGPO_AGG_MODES:
        return f"gigpo_spec agg_mode must be one of {GIGPO_AGG_MODES}"
    return None


def resolve_gigpo_spec(spec: dict[str, Any]) -> dict[str, Any]:
    err = gigpo_spec_error(spec)
    if err:
        raise ValueError(err)
    return dict(DEFAULT_GIGPO_SPEC, **spec)


def _prog_bin(norm_dist: float) -> int:
    """Coarse 4-bin quantization of normalized distance-to-goal (crucial for articulated/joint tasks)."""
    if type(norm_dist) not in (int, float) or not math.isfinite(norm_dist) or norm_dist < 0.0:
        return -1
    if norm_dist < 0.25:
        return 0
    if norm_dist < 0.65:
        return 1
    if norm_dist < 0.98:
        return 2
    return 3


def anchor_state_key(row: dict[str, Any], *, scope_key: Any,
                     include_perc_called: bool = True,
                     extra_fn: Callable[[dict[str, Any]], tuple] | None = None) -> tuple:
    """Discrete privileged physical anchor s_tilde for one live request row."""
    f = row.get("f") or {}
    phase = str(row.get("phase") or "unknown")
    active_goal = str(row.get("active_goal") or "")
    grip_closed = int(float(f.get("grip_closed") or 0.0) > 0.5)
    pbin = 0 if phase == "solved" else _prog_bin(float(f.get("norm_dist", -1.0)))
    if include_perc_called:
        perc_called = int(float(f.get("perc_called") or 0.0) > 0.5)
        base: tuple = (scope_key, active_goal, phase, grip_closed, perc_called, pbin)
    else:
        base = (scope_key, active_goal, phase, grip_closed, pbin)
    if extra_fn is not None:
        return base + tuple(extra_fn(row))
    return base


def first_stably_solved_pos(rows: list[dict[str, Any]], final_success: bool) -> int | None:
    """0-based index into ``rows`` of the first live request in the final unbroken all_sat=True suffix of a successful
    episode; None if the episode did not end in host success or the last mark was not yet all_sat."""
    if not final_success or not rows:
        return None
    pos: int | None = None
    for k in range(len(rows) - 1, -1, -1):
        if bool((rows[k].get("f") or {}).get("all_sat")):
            pos = k
        else:
            break
    return pos


def discounted_step_returns(rows: list[dict[str, Any]], terminal_return: float,
                            imm_costs: dict[int, float] | None, gamma: float) -> dict[int, float]:
    """GiGPO Eq. (5): R_t = sum_{k=t}^{T-1} gamma^{k-t} c_k + gamma^{T-1-t} R_terminal, keyed by request_index."""
    out: dict[int, float] = {}
    acc = float(terminal_return)
    for k in range(len(rows) - 1, -1, -1):
        req_idx = int(rows[k]["request_index"])
        c = float(imm_costs.get(req_idx, 0.0)) if imm_costs else 0.0
        if k == len(rows) - 1:
            acc = c + float(terminal_return)
        else:
            acc = c + gamma * acc
        out[req_idx] = acc
    return out


def apply_gigpo_advantages(keyed: list[dict[str, float] | None], buf: dict[str, Any],
                           ep_records: dict[int, dict[str, Any]], group_keys: list[Any] | None,
                           sigma: float, spec: dict[str, Any], *,
                           extra_anchor_fn: Callable[[dict[str, Any]], tuple] | None = None,
                           audit_out: list[dict[str, Any]] | None = None,
                           audit_utility: dict[tuple[int, int], float] | None = None,
                           eps: float = 1e-6) -> None:
    """In-place PA-GiGPO hierarchical advantage computation over a batch of scored episodes.

    ep_records[i] carries:
      rows, task_key, adv_gae ({req_idx: A_gae}), imm ({req_idx: c_t} | None), ret (terminal/staged return),
      total_return (float), host_success (bool), agent_finished (bool), rids ({req_idx: response_id}), buf_start (int).
    """
    cfg = resolve_gigpo_spec(spec)
    omega = float(cfg["omega"])
    gamma = float(cfg["gamma"])
    step_mode = cfg["step_mode"]
    mc_blend = float(cfg["mc_blend"])
    norm_mode = cfg["norm"]
    scope_mode = cfg["scope"]
    singleton_mode = cfg["singleton"]
    decouple = bool(cfg["decouple_solved_suffix"])
    include_perc_called = bool(cfg["anchor_include_perc_called"])
    agg_mode = str(cfg["agg_mode"])
    loro_mode = agg_mode in ("raw_loro", "shrunk_loro")

    # 1. Episode-level groups (start_group when available and >= 2 members)
    groups: dict[Any, list[int]] = {}
    if group_keys is not None:
        for i in ep_records:
            gk = group_keys[i]
            if gk is not None:
                groups.setdefault(gk, []).append(i)

    group_stats = {"groups": 0, "fallback_episodes": 0, "flat_groups": 0, "outcome_abs": 0.0,
                   "episodes": 0, "outcome_mean_absmax": 0.0, "group_sizes": {}}
    group_base: dict[int, float] = {}
    if group_keys is not None:
        for i in ep_records:
            members = groups.get(group_keys[i], [])
            if len(members) < 2:
                group_stats["fallback_episodes"] += 1
        for members in groups.values():
            if len(members) < 2:
                continue
            group_stats["groups"] += 1
            totals = [ep_records[i]["total_return"] for i in members]
            base = sum(totals) / len(totals)
            group_stats["flat_groups"] += max(totals) - min(totals) < 1e-9
            group_stats["outcome_mean_absmax"] = max(
                group_stats["outcome_mean_absmax"],
                abs(sum(t - base for t in totals) / len(totals)),
            )
            group_stats["group_sizes"][len(members)] = group_stats["group_sizes"].get(len(members), 0) + 1
            for i, total in zip(members, totals):
                group_base[i] = base
                group_stats["outcome_abs"] += abs(total - base)
                group_stats["episodes"] += 1
        buf["group_stats"] = group_stats

    # 2. Build step utilities U_{i,t} and Anchor State Groups G^S(s_tilde)
    anchor_buckets: dict[tuple, list[tuple[int, int, float]]] = {}
    sat_pos: dict[int, int | None] = {}
    step_meta: dict[tuple[int, int], tuple[tuple, float, float, float, bool, bool, bool]] = {}
    anchor_accepted_cnt: dict[tuple, int] = {}
    anchor_lingering_cnt: dict[tuple, int] = {}

    for i, rec in ep_records.items():
        rows = rec["rows"]
        adv_gae: dict[int, float] = rec["adv_gae"]
        u_mc = discounted_step_returns(rows, rec["ret"], rec["imm"], gamma)
        ksat = first_stably_solved_pos(rows, rec["host_success"]) if decouple else None
        sat_pos[i] = ksat

        if scope_mode == "task":
            skey = ("task", rec["task_key"])
        else:
            gk = group_keys[i] if group_keys is not None else None
            skey = ("group", gk) if (gk is not None and len(groups.get(gk, ())) >= 2) else ("ep", i)

        n_rows = len(rows)
        agent_fin = bool(rec["agent_finished"])
        for k, row in enumerate(rows):
            req_idx = int(row["request_index"])
            g_val = float(adv_gae[req_idx])
            m_val = float(u_mc[req_idx])
            if step_mode == "mc":
                u = m_val
            elif step_mode == "gae":
                u = g_val
            else:
                u = (1.0 - mc_blend) * g_val + mc_blend * m_val
            if audit_utility is not None:
                u = audit_utility[(i, req_idx)]
            akey = anchor_state_key(
                row,
                scope_key=skey,
                include_perc_called=include_perc_called,
                extra_fn=extra_anchor_fn,
            )
            anchor_buckets.setdefault(akey, []).append((i, req_idx, u))
            if audit_out is not None:
                in_suf = decouple and (ksat is not None) and (k >= ksat)
                is_acc = in_suf and agent_fin and (k == n_rows - 1)
                is_ling = in_suf and not is_acc
                step_meta[(i, req_idx)] = (akey, m_val, g_val, u, in_suf, is_acc, is_ling)
                if is_acc:
                    anchor_accepted_cnt[akey] = anchor_accepted_cnt.get(akey, 0) + 1
                elif is_ling:
                    anchor_lingering_cnt[akey] = anchor_lingering_cnt.get(akey, 0) + 1

    # 3. Compute Step Relative Advantage A^S(a_{i,t}) within each anchor group G^S(s_tilde)
    step_adv: dict[tuple[int, int], float] = {}
    is_singleton: dict[tuple[int, int], bool] = {}
    anchor_baseline: dict[tuple[int, int], float | None] = {}
    anchor_m_by_key: dict[tuple, int] = {}
    anchor_n_by_key: dict[tuple, int] = {}

    for akey, items in anchor_buckets.items():
        n_items = len(items)
        by_ep: dict[int, list[float]] = {}
        for i0, _, u in items:
            by_ep.setdefault(i0, []).append(u)
        m_rollouts = len(by_ep)
        anchor_m_by_key[akey] = m_rollouts
        anchor_n_by_key[akey] = n_items
        ep_means = {ep_i: sum(us) / len(us) for ep_i, us in by_ep.items()}

        if agg_mode == "request_equal":
            if n_items < 2:
                i0, r0, u0 = items[0]
                is_singleton[(i0, r0)] = True
                step_adv[(i0, r0)] = 0.0
                anchor_baseline[(i0, r0)] = u0
                continue
            vals = [u for _, _, u in items]
            mean_u = sum(vals) / n_items
            if norm_mode == "std":
                std_u = math.sqrt(sum((u - mean_u) ** 2 for u in vals) / n_items)
                denom: float | None = (std_u + eps) if std_u >= 1e-8 else None
            else:
                denom = 1.0
            for i0, r0, u in items:
                is_singleton[(i0, r0)] = False
                anchor_baseline[(i0, r0)] = mean_u
                step_adv[(i0, r0)] = 0.0 if denom is None else (u - mean_u) / denom

        elif agg_mode == "rollout_equal":
            if n_items < 2:
                i0, r0, u0 = items[0]
                is_singleton[(i0, r0)] = True
                step_adv[(i0, r0)] = 0.0
                anchor_baseline[(i0, r0)] = u0
                continue
            mean_r = sum(ep_means.values()) / m_rollouts
            if norm_mode == "std":
                var_r = sum(
                    sum((u - mean_r) ** 2 for u in us) / len(us)
                    for us in by_ep.values()
                ) / m_rollouts
                std_r = math.sqrt(var_r)
                denom = (std_r + eps) if std_r >= 1e-8 else None
            else:
                denom = 1.0
            for i0, r0, u in items:
                is_singleton[(i0, r0)] = False
                anchor_baseline[(i0, r0)] = mean_r
                step_adv[(i0, r0)] = 0.0 if denom is None else (u - mean_r) / denom

        else:
            # raw_loro / shrunk_loro: leave-one-rollout-out baseline across independent rollouts in G^S(s_tilde)
            if m_rollouts < 2:
                for i0, r0, _ in items:
                    is_singleton[(i0, r0)] = True
                    # No independent peer exists. The defined micro advantage is zero.
                    anchor_baseline[(i0, r0)] = None
                    step_adv[(i0, r0)] = 0.0
                continue
            shrink = ((m_rollouts - 1.0) / m_rollouts) if agg_mode == "shrunk_loro" else 1.0
            peer_stats = {}
            for ep in by_ep:
                # Exclude the focal rollout before summation so its magnitude cannot
                # influence the floating-point value of the external baseline.
                ext_vals = [v for j, v in ep_means.items() if j != ep]
                b_ext = math.fsum(ext_vals) / len(ext_vals)
                if norm_mode == "std":
                    std_ext = math.sqrt(sum((v - b_ext) ** 2 for v in ext_vals) / len(ext_vals))
                    denom = (std_ext + eps) if std_ext >= 1e-8 else None
                else:
                    denom = 1.0
                peer_stats[ep] = (b_ext, denom)
            for i0, r0, u in items:
                b_ext, denom = peer_stats[i0]
                is_singleton[(i0, r0)] = False
                anchor_baseline[(i0, r0)] = b_ext
                step_adv[(i0, r0)] = 0.0 if denom is None else shrink * ((u - b_ext) / denom)

    # 4. Combine Macro A^E and Micro A^S with M1 Solved-Suffix Decoupling
    n_total_steps = 0
    n_singletons = 0
    step_abs_sum = 0.0
    ep_abs_sum = 0.0
    decoupled_lingering = 0
    decoupled_finish = 0
    missed_protected = 0

    for i, rec in ep_records.items():
        rows = rec["rows"]
        adv_gae = rec["adv_gae"]
        imm = rec["imm"] or {}
        rids = rec["rids"]
        start = rec["buf_start"]
        gae_mean = sum(adv_gae.values()) / len(adv_gae) if adv_gae else 0.0
        has_group = i in group_base
        ksat = sat_pos[i]
        missed_finish = bool(rec["host_success"] and not rec["agent_finished"])

        # Pre-success physical total return on missed-finish episodes (uncorrupted by forgetting finish())
        if decouple and missed_finish and ksat is not None:
            pre_indices = {int(rows[k]["request_index"]) for k in range(ksat)}
            phys_total = 1.0 + sum(v for req_idx, v in imm.items() if req_idx in pre_indices)
        else:
            phys_total = rec["total_return"]

        combined: dict[int, float] = {}
        for k, row in enumerate(rows):
            req_idx = int(row["request_index"])
            n_total_steps += 1
            sing = is_singleton[(i, req_idx)]
            if sing:
                n_singletons += 1

            in_solved_suffix = decouple and (ksat is not None) and (k >= ksat)
            is_accepted_finish = in_solved_suffix and bool(rec["agent_finished"]) and (k == len(rows) - 1)
            is_lingering_solved = in_solved_suffix and not is_accepted_finish

            if not has_group:
                # Fallback episode without >=2 group peers: preserve critic GAE baseline + multi-visit step signal
                base_gae = float(adv_gae[req_idx])
                a_step_val = 0.0 if sing else step_adv[(i, req_idx)]
                ep_abs_sum += abs(base_gae)
                step_abs_sum += abs(omega * a_step_val)
                combined[req_idx] = base_gae + omega * a_step_val
                if audit_out is not None:
                    akey, m_val, g_val, u_val, in_suf, is_acc, is_ling = step_meta[(i, req_idx)]
                    audit_out.append({
                        "ep_idx": i,
                        "request_index": req_idx,
                        "pos_in_ep": k,
                        "n_ep_requests": len(rows),
                        "anchor_key": akey,
                        "anchor_M": anchor_m_by_key[akey],
                        "anchor_group_size": anchor_n_by_key[akey],
                        "anchor_baseline": anchor_baseline[(i, req_idx)],
                        "is_singleton": sing,
                        "u_mc": m_val,
                        "a_gae": g_val,
                        "u_step": u_val,
                        "a_step_raw": step_adv[(i, req_idx)],
                        "a_step": a_step_val,
                        "a_macro": base_gae,
                        "a_final": combined[req_idx],
                        "in_solved_suffix": in_suf,
                        "is_accepted_finish": is_acc,
                        "is_lingering_solved": is_ling,
                        "missed_finish": missed_finish,
                        "has_group": False,
                        "n_accepted_in_anchor": anchor_accepted_cnt.get(akey, 0),
                        "n_lingering_in_anchor": anchor_lingering_cnt.get(akey, 0),
                    })
                continue

            base = group_base[i]
            if is_lingering_solved:
                # Lingering on an already-solved state: never inherit positive episode free-ride
                decoupled_lingering += 1
                a_ep = min(0.0, float(rec["total_return"] - base)) if missed_finish else 0.0
                if loro_mode:
                    a_step = 0.0 if sing else step_adv[(i, req_idx)]
                elif sing:
                    a_step = float(adv_gae[req_idx]) if missed_finish else min(0.0, float(adv_gae[req_idx] - gae_mean))
                else:
                    a_step = step_adv[(i, req_idx)]
                    if missed_finish:
                        a_step = min(a_step, float(adv_gae[req_idx]))
            else:
                if is_accepted_finish:
                    decoupled_finish += 1
                    a_ep = float(rec["total_return"] - base)
                elif decouple and missed_finish and (ksat is not None) and (k < ksat):
                    missed_protected += 1
                    a_ep = float(phys_total - base)
                else:
                    a_ep = float(rec["total_return"] - base)

                if loro_mode:
                    a_step = 0.0 if sing else step_adv[(i, req_idx)]
                elif sing:
                    a_step = float(adv_gae[req_idx] - gae_mean) if singleton_mode == "critic" else 0.0
                else:
                    a_step = step_adv[(i, req_idx)]

            ep_abs_sum += abs(a_ep)
            step_abs_sum += abs(omega * a_step)
            combined[req_idx] = a_ep + omega * a_step
            if audit_out is not None:
                akey, m_val, g_val, u_val, in_suf, is_acc, is_ling = step_meta[(i, req_idx)]
                audit_out.append({
                    "ep_idx": i,
                    "request_index": req_idx,
                    "pos_in_ep": k,
                    "n_ep_requests": len(rows),
                    "anchor_key": akey,
                    "anchor_M": anchor_m_by_key[akey],
                    "anchor_group_size": anchor_n_by_key[akey],
                    "anchor_baseline": anchor_baseline[(i, req_idx)],
                    "is_singleton": sing,
                    "u_mc": m_val,
                    "a_gae": g_val,
                    "u_step": u_val,
                    "a_step_raw": step_adv[(i, req_idx)],
                    "a_step": a_step,
                    "a_macro": a_ep,
                    "a_final": combined[req_idx],
                    "in_solved_suffix": in_suf,
                    "is_accepted_finish": is_acc,
                    "is_lingering_solved": is_ling,
                    "missed_finish": missed_finish,
                    "has_group": True,
                    "n_accepted_in_anchor": anchor_accepted_cnt.get(akey, 0),
                    "n_lingering_in_anchor": anchor_lingering_cnt.get(akey, 0),
                })

        rec["adv_combined"] = combined
        keyed[i] = {rids[req_idx]: val / sigma for req_idx, val in combined.items() if req_idx in rids}
        buf["adv"][start:start + len(combined)] = list(combined.values())

    non_sing_sizes = [len(v) for key, v in anchor_buckets.items()
                      if (anchor_m_by_key[key] if loro_mode else len(v)) >= 2]
    all_sizes = [len(v) for v in anchor_buckets.values()]
    all_ms = list(anchor_m_by_key.values())
    buf["gigpo_stats"] = {
        "gigpo/anchor_groups": len(anchor_buckets),
        "gigpo/active_anchor_groups": len(non_sing_sizes),
        "gigpo/singleton_frac": n_singletons / max(1, n_total_steps),
        "gigpo/mean_group_size": sum(all_sizes) / max(1, len(all_sizes)),
        "gigpo/max_group_size": max(all_sizes, default=0),
        "gigpo/mean_anchor_m": sum(all_ms) / max(1, len(all_ms)),
        "gigpo/ep_adv_abs_mean": ep_abs_sum / max(1, n_total_steps),
        "gigpo/step_adv_abs_mean": step_abs_sum / max(1, n_total_steps),
        "gigpo/decoupled_lingering_reqs": decoupled_lingering,
        "gigpo/decoupled_finish_reqs": decoupled_finish,
        "gigpo/missed_protected_reqs": missed_protected,
    }


# ---------------------------------------------------------------- stratified termination-aware request selection (M1)
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def termination_critical_proxy_indices(episode_dir: Path, proxy_requests: list[dict[str, Any]]) -> set[int]:
    """Proxy request indices that issued a finish() attempt (accepted or gate-rejected) plus the episode's final live
    driver request, joined by response_id."""
    episode_dir = Path(episode_dir)
    live = [r for r in _read_jsonl(episode_dir / "driver" / "requests.jsonl")
            if not r.get("replayed") and type(r.get("index")) is int and r.get("response_id")]
    if not live:
        return set()
    live.sort(key=lambda r: int(r["index"]))
    by_rid = {str(q.get("response_id")): int(q["request_index"])
              for q in proxy_requests if q.get("response_id") and type(q.get("request_index")) is int}

    critical_driver_rids: set[str] = {str(live[-1]["response_id"])}

    resp_by_idx = {int(r["request"]): r for r in _read_jsonl(episode_dir / "driver" / "responses.jsonl")
                   if type(r.get("request")) is int}
    for r in live:
        resp = resp_by_idx.get(int(r["index"])) or {}
        for item in resp.get("items") or ():
            if item.get("type") == "custom_tool_call" and item.get("name") == "python":
                code = str(item.get("input") or "")
                if "finish(" in code:
                    critical_driver_rids.add(str(r["response_id"]))
                    break

    return {by_rid[rid] for rid in critical_driver_rids if rid in by_rid}


def stratified_select_indices(eligible: list[dict[str, Any]], max_training_requests: int, *,
                              seed: int, mandatory_request_indices: set[int]) -> tuple[list[tuple[int, float]], list[int]]:
    """Unbiased Horvitz-Thompson stratified selection without replacement.

    Returns ([(pos_in_eligible, inclusion_probability), ...] sorted by pos, sorted mandatory_request_indices in eligible).
    """
    n_elig = len(eligible)
    if n_elig == 0:
        return [], []
    if max_training_requests < 0 or max_training_requests >= n_elig:
        mand = sorted(int(q["request_index"]) for q in eligible if int(q["request_index"]) in mandatory_request_indices)
        return [(i, 1.0) for i in range(n_elig)], mand

    mand_pos = [i for i, q in enumerate(eligible) if int(q["request_index"]) in mandatory_request_indices]
    mand_req_ids = sorted(int(eligible[i]["request_index"]) for i in mand_pos)
    rng = random.Random(seed)

    if len(mand_pos) >= max_training_requests:
        chosen_mand = sorted(rng.sample(mand_pos, max_training_requests))
        p = max_training_requests / len(mand_pos)
        return [(i, p) for i in chosen_mand], mand_req_ids

    rem_slots = max_training_requests - len(mand_pos)
    mand_pos_set = set(mand_pos)
    rem_pool = [i for i in range(n_elig) if i not in mand_pos_set]
    chosen_rem = rng.sample(rem_pool, rem_slots) if rem_slots > 0 else []
    p_rem = rem_slots / len(rem_pool) if rem_pool else 1.0
    out = [(i, 1.0) for i in mand_pos] + [(i, p_rem) for i in chosen_rem]
    out.sort(key=lambda x: x[0])
    return out, mand_req_ids


__all__ = [
    "DEFAULT_GIGPO_SPEC",
    "GIGPO_AGG_MODES",
    "GIGPO_NORMS",
    "GIGPO_SCOPES",
    "GIGPO_SINGLETONS",
    "GIGPO_STEP_MODES",
    "anchor_state_key",
    "apply_gigpo_advantages",
    "discounted_step_returns",
    "first_stably_solved_pos",
    "gigpo_spec_error",
    "resolve_gigpo_spec",
    "stratified_select_indices",
    "termination_critical_proxy_indices",
]
