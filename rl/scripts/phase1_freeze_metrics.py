"""Compute pre-scaling metrics for the proposed true/raw_loro pair from Step 0 CSVs."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


Request = tuple[int, str, int]  # collection round, rollout SID, request index


def request_identity(key: Request) -> dict:
    step, sid, index = key
    return {"step": step, "sid": sid, "request_index": index, "request_id": f"{sid}:r{index}"}


def verify_rollout_group_scopes(rollouts, requests, steps, skip_verdicts):
    """Match both raw_loro anchor definitions to the independent G=4 start in rollouts.jsonl."""
    steps = set(steps)
    groups = defaultdict(list)
    round_sizes = defaultdict(int)
    seen_sids = set()
    for row in rollouts:
        step = row["step"]
        if step not in steps:
            continue
        sid, label = row["sid"], row["start_group"]
        if not sid or sid in seen_sids or label is None:
            raise ValueError(f"Missing or repeated rollout identity: round={step}, start_group={label}, sid={sid}")
        seen_sids.add(sid)
        # Step 0's episode fallback uses the slot among *all* raw rows of this round.
        groups[step, label].append((round_sizes[step], row))
        round_sizes[step] += 1
    if round_sizes.keys() != steps:
        raise ValueError("Rollout archive and requested analysis rounds differ")

    scope_by_sid = {}
    rounds_by_label = defaultdict(set)
    eligible_sizes = {m: 0 for m in range(5)}
    no_start_id = 0
    for (step, label), members in groups.items():
        starts = {(r["suite"], r["task_id"], r["seed"], r["start_id"]) for _, r in members}
        if len(members) != 4 or len(starts) != 1:
            raise ValueError(f"Round {step}, start_group {label}: expected four SIDs from one task, seed and start")
        suite, task, seed, start = starts.pop()
        no_start_id += start is None
        rounds_by_label[label].add(step)
        eligible = [(slot, r) for slot, r in members
                    if r["verdict"] not in skip_verdicts and r["full_completion_tokens"] > 0]
        eligible_sizes[len(eligible)] += 1
        for slot, r in eligible:
            scope_by_sid[step, r["sid"]] = (
                ["group", [step, label, suite, task, seed]] if len(eligible) >= 2 else ["ep", slot]
            )

    if {(step, sid) for step, sid, _ in requests} != scope_by_sid.keys():
        raise ValueError("Credit table SIDs differ from the eligible G=4 rollouts")
    anchors = {"true": set(), "false": set()}
    single_episode_anchors = {"true": set(), "false": set()}
    single_episode_requests = 0
    for (step, sid, index), row in requests.items():
        expected = scope_by_sid[step, sid]
        fallback = expected[0] == "ep"
        single_episode_requests += fallback
        for flag, anchor, m in (("true", row["anchor"], row["M"]),
                                ("false", row["anchor_perc_false"], row["M_perc_false"])):
            scope = json.loads(anchor)[0]
            if scope != expected:
                raise ValueError(f"perc={flag} anchor scope mismatch at {(step, sid, index)}: got {scope}, expected {expected}")
            anchors[flag].add((step, anchor))
            if fallback:
                if m != 1:
                    raise ValueError(f"perc={flag} single-episode anchor has M={m} at {(step, sid, index)}")
                single_episode_anchors[flag].add((step, anchor))

    return {
        "status": "verified_against_rollouts", "group_key": ["step", "start_group"], "group_size": 4,
        "n_rounds": len(steps), "n_groups": len(groups), "n_rollouts": sum(round_sizes.values()),
        "n_distinct_sids": len(seen_sids), "n_eligible_sids": len(scope_by_sid),
        "groups_by_eligible_rollouts": eligible_sizes, "groups_without_start_id": no_start_id,
        "n_distinct_start_group_labels": len(rounds_by_label),
        "start_group_labels_reused_across_rounds": sum(len(rounds) > 1 for rounds in rounds_by_label.values()),
        "n_checked_requests": len(requests), "n_checked_anchors_by_perc": {k: len(v) for k, v in anchors.items()},
        "episode_scope_fallback_anchors_by_perc": {k: len(v) for k, v in single_episode_anchors.items()},
        "episode_scope_fallback_requests": single_episode_requests,
    }


@dataclass(frozen=True)
class Credit:
    anchor: str
    trajectories: int
    visits: int
    utility: float
    micro: float
    macro: float
    combined: float


def _read_table(path, step_mode, include_perc, modes):
    tables = {mode: {} for mode in modes}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            mode = row["aggregation"]
            if mode not in tables:
                continue
            if row["step_mode"] != step_mode or row["include_perc"] != str(include_perc):
                raise ValueError(f"{path}: unexpected step_mode or perception flag")
            key = (int(row["step"]), row["sid"], int(row["request_index"]))
            if key in tables[mode]:
                raise ValueError(f"{path}: duplicate {mode} request {key}")
            tables[mode][key] = Credit(
                row["anchor"], int(row["M"]), int(row["N"]), float(row["utility"]),
                float(row["micro"]), float(row["macro"]), float(row["combined"]),
            )
    return tables


def _raw_loro(rows, utilities):
    # norm=none. Each other trajectory contributes exactly one within-anchor mean.
    buckets = defaultdict(lambda: defaultdict(list))
    for key, row in rows.items():
        step, sid, _ = key
        buckets[step, row.anchor][sid].append(key)
    micro = {}
    for visits in buckets.values():
        means = {sid: sum(utilities[k] for k in keys) / len(keys) for sid, keys in visits.items()}
        m, n = len(visits), sum(map(len, visits.values()))
        for sid, keys in visits.items():
            baseline = math.fsum(v for peer, v in means.items() if peer != sid) / (m - 1) if m > 1 else None
            for key in keys:
                if (rows[key].trajectories, rows[key].visits) != (m, n):
                    raise ValueError(f"Archive M/N differs from the observed raw_loro bucket for {key}")
                micro[key] = utilities[key] - baseline if baseline is not None else 0.0
    return micro


def _check_archived_raw(rows, utility, omega):
    rebuilt = _raw_loro(rows, utility)
    for key, row in rows.items():
        if (not math.isclose(rebuilt[key], row.micro, abs_tol=1e-12, rel_tol=1e-12)
                or not math.isclose(row.macro + omega * row.micro, row.combined, abs_tol=1e-12, rel_tol=1e-12)):
            raise ValueError(f"Recomputed credit differs from the archived raw_loro credit for {key}")


def _ratio(a, b):
    return a / b if b else None


def _pearson(a, b):
    if len(a) < 2 or min(a) == max(a) or min(b) == max(b):
        return None
    return statistics.correlation(a, b)


def _scale(macro, micro, omega):
    mean_macro = statistics.fmean(map(abs, macro))
    mean_micro = statistics.fmean(map(abs, micro))
    weighted = omega * mean_micro
    return {
        "std_A_step": statistics.pstdev(micro), "mean_abs_A_step": mean_micro,
        "mean_abs_A_macro": mean_macro, "micro_abs_share": _ratio(weighted, mean_macro + weighted),
        "macro_abs_share": _ratio(mean_macro, mean_macro + weighted),
        "micro_to_macro_abs_ratio": _ratio(weighted, mean_macro), "corr_macro_micro": _pearson(macro, micro),
    }


def _tails(by_request):
    if not by_request:
        return {"n": 0, "std_A_step": None, "p95_abs_A_step": None, "p99_abs_A_step": None,
                "max_abs_A_step": None, "max_abs_request": None}
    values = by_request.values()
    ordered = sorted(map(abs, values))
    largest = min(key for key, value in by_request.items() if abs(value) == ordered[-1])

    def percentile(q):
        pos = q * (len(ordered) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])

    return {"n": len(values), "std_A_step": statistics.pstdev(values),
            "p95_abs_A_step": percentile(.95), "p99_abs_A_step": percentile(.99), "max_abs_A_step": ordered[-1],
            "max_abs_request": {**request_identity(largest), "A_step": by_request[largest]}}


def _sign(x):
    return (x > 0) - (x < 0)


def _changes(ref, raw):
    pairs = [(_sign(a), _sign(b)) for a, b in zip(ref, raw)]
    return {
        "mean_abs_delta": statistics.fmean(abs(a - b) for a, b in zip(ref, raw)),
        "sign_change_rate": sum(a != b for a, b in pairs) / len(pairs),
        "strict_reversal_rate": sum(a * b == -1 for a, b in pairs) / len(pairs),
    }


def compute(audit_dir: Path, manifest: dict) -> tuple[dict, dict[str, dict[Request, float]]]:
    """Return summary metrics and unscaled final advantages by mode and request."""
    report, combined, _ = compute_details(audit_dir, manifest)
    return report, combined


def compute_details(audit_dir: Path, manifest: dict) -> tuple[dict, dict[str, dict[Request, float]], dict[Request, dict]]:
    """Also return paired, unscaled credits on the true anchors, keyed by round, SID and request index."""
    spec = manifest["resolved_wave1_credit_parameters"]["B1"]
    if (spec["norm"], spec["omega"], spec["gamma"], spec["mc_blend"]) != ("none", 1.0, 0.95, 0.5):
        raise ValueError("Expected the audited Wave 1 unnormalized half-GAE/half-MC blend, gamma=.95, omega=1")
    modes = ("raw_loro", "shrunk_loro", "request_equal")
    boot_tables = _read_table(audit_dir / "03_baselines_boot_perc_true.csv", "boot", True, modes)
    archived_mc = _read_table(audit_dir / "03_baselines_mc_perc_false.csv", "mc", False, ("raw_loro",))["raw_loro"]
    boot = boot_tables["raw_loro"]
    if not boot or any(rows.keys() != boot.keys() for rows in (*boot_tables.values(), archived_mc)):
        raise ValueError("The Boot and MC comparison tables must cover the same nonempty request set")
    if any(row.macro != archived_mc[k].macro for k, row in boot.items()):
        raise ValueError("The Boot and MC comparison tables disagree on shared macro advantage")
    boot_utility = {k: row.utility for k, row in boot.items()}
    mc_utility = {k: archived_mc[k].utility for k in boot}
    omega = spec["omega"]
    _check_archived_raw(boot, boot_utility, omega)
    _check_archived_raw(archived_mc, mc_utility, omega)

    # The raw utilities precede anchor construction, so the MC export can be
    # regrouped on the true anchors. Recover GAE from the archived 50/50 blend.
    gae_utility = {k: 2 * boot_utility[k] - mc_utility[k] for k in boot}
    micros = {"boot": {k: row.micro for k, row in boot.items()},
              "mc": _raw_loro(boot, mc_utility), "gae": _raw_loro(boot, gae_utility)}
    macro = [row.macro for row in boot.values()]
    combined = {mode: {k: row.macro + omega * micro[k] for k, row in boot.items()}
                for mode, micro in micros.items()}
    scales = {mode: _scale(macro, [micro[k] for k in boot], omega) for mode, micro in micros.items()}
    m2 = [k for k, row in boot.items() if row.trajectories == 2]
    legacy = boot_tables["request_equal"]
    changes = {field: _changes([getattr(legacy[k], attr) for k in boot], [getattr(boot[k], attr) for k in boot])
               for field, attr in (("A_step", "micro"), ("A_final", "combined"))}
    by_m = {}
    for m in (2, 3, 4):
        keys = [k for k, row in boot.items() if row.trajectories == m]
        cohort = {"n_requests": len(keys), "n_anchors": len({(k[0], boot[k].anchor) for k in keys})}
        for mode in ("boot", "mc"):
            values = {k: micros[mode][k] for k in keys}
            cohort[mode] = {**_scale([boot[k].macro for k in keys], list(values.values()), omega),
                            **_tails(values)} if keys else None
        cohort["mc_to_boot_step_std_ratio"] = _ratio(cohort["mc"]["std_A_step"], cohort["boot"]["std_A_step"]) if keys else None
        by_m[str(m)] = cohort

    requests = {}
    for key, row in boot.items():
        paired = {
            **request_identity(key), "anchor": row.anchor, "M": row.trajectories,
            "anchor_perc_false": archived_mc[key].anchor, "M_perc_false": archived_mc[key].trajectories,
            "N": row.visits, "A_macro": row.macro, "b1_A_step": legacy[key].micro, "b1_A_final": legacy[key].combined,
            "c1_A_step": row.micro, "c1_A_final": row.combined, "b2_A_step": micros["mc"][key],
            "b2_A_final": combined["mc"][key], "gae_A_step": micros["gae"][key],
        }
        for candidate, reference in (("c1", "b1"), ("b2", "c1")):
            for field in ("A_step", "A_final"):
                a, b = paired[f"{candidate}_{field}"], paired[f"{reference}_{field}"]
                paired[f"{candidate}_minus_{reference}_{field}"] = a - b
                paired[f"{candidate}_vs_{reference}_{field}_sign_changed"] = _sign(a) != _sign(b)
                paired[f"{candidate}_vs_{reference}_{field}_strict_reversal"] = _sign(a) * _sign(b) == -1
        requests[key] = paired
    return {
        "n_requests": len(boot), "scale": scales,
        "gae_mc_pearson": _pearson(list(gae_utility.values()), list(mc_utility.values())),
        "gae_mc_step_pearson": _pearson([micros["gae"][k] for k in boot], [micros["mc"][k] for k in boot]),
        "mc_to_boot_step_std_ratio": _ratio(scales["mc"]["std_A_step"], scales["boot"]["std_A_step"]),
        "m2_boot": {mode: _tails({k: boot_tables[mode][k].micro for k in m2}) for mode in modes},
        "raw_loro_by_m": by_m,
        "raw_vs_v1_boot": changes,
    }, combined, requests
