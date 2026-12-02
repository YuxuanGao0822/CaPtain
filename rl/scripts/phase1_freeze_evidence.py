"""Read the Step 0 archive for the true/raw_loro C1/B2 review."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.phase1_freeze_metrics import compute_details, request_identity, verify_rollout_group_scopes


PERC_FIELDS = ("pure_perception_requests", "pure_perception_request_share",
               "pure_perception_abs_mass_share", "pure_perception_mean_signed_A")
ARCHIVED_SCHEMES = ("official_captain", "pa_gigpo_v1_b1", "v2_boot_raw_loro_pfalse",
                    "v2_mc_raw_loro_pfalse", "v2_boot_shrunk_loro_ptrue",
                    "v2_boot_shrunk_loro_pfalse", "v2_mc_shrunk_loro_pfalse")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _archived_file(candidates, expected_sha):
    paths = list(dict.fromkeys(candidates))
    for path in paths:
        if path.is_file() and _sha256(path) == expected_sha:
            return path
    raise ValueError(f"No archive file matches {expected_sha} among {paths}")


def _scaled_perception(combined, mask, sigma, audit):
    """Apply the same per-scheme sigma recurrence as Step 0's _evaluate_credit_scheme."""
    if combined.keys() != mask.keys():
        raise ValueError("Live request identities in the B1 traces and the credit table differ")
    rounds = defaultdict(list)
    for key, value in combined.items():
        rounds[key[0]].append((key, value))
    scaled, pure, round_scales = [], [], []
    for step in sorted(rounds):
        entries = rounds[step]
        round_scales.append({"round": step, "n_requests": len(entries), "sigma_before": sigma})
        for key, value in entries:
            advantage = value / sigma
            scaled.append(advantage)
            if mask[key]:
                pure.append(advantage)
        observed = audit._std([v for _, v in entries]) if len(entries) > 1 else sigma
        if observed > 0:
            sigma = audit.CC.ema_std(sigma, observed)
    mass = sum(map(abs, scaled))
    negative = [a for a in pure if a < 0]
    return {
        "rounds": round_scales, "n_requests": len(scaled), "pure_perception_requests": len(pure),
        "pure_perception_request_share": audit._fraction(len(pure), len(scaled)),
        "pure_perception_abs_mass_share": audit._fraction(sum(map(abs, pure)), mass),
        "pure_perception_mean_signed_A": sum(pure) / len(pure) if pure else None,
        "pure_perception_negative_requests": len(negative),
        "pure_perception_negative_rate": audit._fraction(len(negative), len(pure)),
        "pure_perception_negative_abs_mass_share_of_all_abs_A": audit._fraction(-sum(negative), mass),
        "pure_perception_mean_abs_A_among_negative": -sum(negative) / len(negative) if negative else None,
    }


def _component(values, mask):
    pure = [v for key, v in values.items() if mask[key]]
    mass = math.fsum(map(abs, values.values()))
    pure_mass = math.fsum(map(abs, pure))
    n_negative = sum(v < 0 for v in pure)
    return {
        "n_requests": len(values), "pure_perception_requests": len(pure),
        "pure_perception_request_share": len(pure) / len(values),
        "pure_perception_abs_mass": pure_mass, "all_requests_abs_mass": mass,
        "pure_perception_abs_mass_share": pure_mass / mass if mass else None,
        "pure_perception_mean_signed_A": math.fsum(pure) / len(pure) if pure else None,
        "pure_perception_negative_requests": n_negative,
        "pure_perception_negative_rate": n_negative / len(pure) if pure else None,
    }


def _paired_perception(enabled, disabled, mask, requests):
    """Report request-paired shifts and the number of start groups that move in each direction."""
    pure_keys = [k for k in enabled if mask[k]]
    n = len(pure_keys)
    turned_negative = sum(disabled[k] >= 0 > enabled[k] for k in pure_keys)
    ceased_negative = sum(enabled[k] >= 0 > disabled[k] for k in pure_keys)
    groups = defaultdict(list)
    for key in pure_keys:
        groups[key[0], requests[key]["start_group"]].append(key)
    group_changes = [math.fsum(enabled[k] - disabled[k] for k in keys) / len(keys) for keys in groups.values()]
    return {
        "n_pure_pairs": n,
        "mean_signed_A_delta": math.fsum(enabled[k] - disabled[k] for k in pure_keys) / n if n else None,
        "nonnegative_to_negative": turned_negative, "negative_to_nonnegative": ceased_negative,
        "negative_rate_delta_pp": 100 * (turned_negative - ceased_negative) / n if n else None,
        "start_groups_with_pure_requests": len(groups),
        "start_groups_mean_signed_A_decreased": sum(change < 0 for change in group_changes),
        "start_groups_mean_signed_A_increased": sum(change > 0 for change in group_changes),
    }


def _key_request_signs(requests):
    categories = defaultdict(list)
    for key in sorted(requests):
        row = requests[key]
        categories[row["event_category"]].append(key)
        if row["pure_perception"]:
            categories["all_pure_perception"].append(key)
        if row["req_type"] in ("grasp_close", "release_open"):
            categories[row["req_type"]].append(key)

    def example(entry):
        key, before, after = entry
        return {**request_identity(key), "before": before, "after": after, "delta": after - before}

    result = {}
    for label, keys in sorted(categories.items()):
        comparisons = {}
        for left, right in (("b1", "c1"), ("c1", "b2")):
            for field in ("A_step", "A_final"):
                pairs = [(k, requests[k][f"{left}_{field}"], requests[k][f"{right}_{field}"]) for k in keys]
                changes = sum((a > 0) != (b > 0) or (a < 0) != (b < 0) for _, a, b in pairs)
                gains = [p for p in pairs if p[1] < 0 < p[2]]
                losses = [p for p in pairs if p[2] < 0 < p[1]]
                comparisons[f"{left}_to_{right}_{field}"] = {
                    "n": len(pairs), "sign_changed": changes, "strict_reversals": len(gains) + len(losses),
                    "nonpositive_to_positive": sum(a <= 0 < b for _, a, b in pairs),
                    "positive_to_nonpositive": sum(b <= 0 < a for _, a, b in pairs),
                    "negative_to_positive_example": example(gains[0]) if gains else None,
                    "positive_to_negative_example": example(losses[0]) if losses else None,
                    "max_abs_delta_request": example(max(pairs, key=lambda p: abs(p[2] - p[1]))),
                }
        result[label] = comparisons
    return result


def _round1_frozen_critic(info, config, roots, audit):
    # FrozenCritic selects the ensemble checkpoint if present, else critic_mlp.pt.
    original = Path(config["critic_dir"])
    directories = [Path(info["path"]), *audit._archived_locations(original, Path(config["workspace"]), roots),
                   *(root / "critic" / original.name for root in roots)]
    expected = info["file_sha256"]
    selected = next(name for name in audit.PC.CRITIC_FILES if name in expected)
    for directory in dict.fromkeys(directories):
        ckpt = next((name for name in audit.PC.CRITIC_FILES if (directory / name).is_file()), None)
        if ckpt == selected and (directory / "feature_spec.json").is_file():
            hashes = {name: _sha256(directory / name) for name in ("feature_spec.json", ckpt)}
            if all(value == expected[name] for name, value in hashes.items()):
                return audit.PC.FrozenCritic(directory), {"critic_dir": str(directory), "file_sha256": hashes}
    raise ValueError(f"Cannot find the manifest-matched B1 frozen physics critic among {directories}")


def _read_trace_perception(audit_dir, source, roots, combined, archived, requests, critic_info=None):
    from scripts import step0_offline_audit as audit

    run = source["run_name"]
    roots = [*roots, Path(source["source_config"]["workspace"]), audit_dir.parent.parent.parent]
    candidates = [Path(source["primary_dir"]), *audit._candidate_run_dirs(run, roots)]
    rollout_path = _archived_file([Path(source["rollouts_file"]), *(p / "rollouts.jsonl" for p in candidates)],
                                  source["rollouts_sha256"])
    metric_path = _archived_file((p / "metrics.jsonl" for p in candidates), source["metrics_sha256"])
    episode_index = audit._build_episode_index(candidates, roots, run)
    steps = set(source["steps_analyzed"])
    b1_values = {k: r["b1_A_final"] for k, r in requests.items()}
    frozen = None
    if critic_info is not None:
        frozen, sigma_source = _round1_frozen_critic(critic_info, source["source_config"], roots, audit)
    mask, raw_frozen, episode_sums = {}, [], []
    rollouts = audit._read_jsonl(rollout_path)
    for rollout in rollouts:
        if (rollout["step"] not in steps or rollout["verdict"] in audit.PC.SKIP_VERDICTS
                or rollout["full_completion_tokens"] <= 0):
            continue
        episode = audit._resolve_ep_dir(rollout["episode_dir"], episode_index)
        if episode is None:
            raise ValueError(f"Missing archived B1 episode for {rollout['sid']}: {rollout['episode_dir']}")
        rids = audit._credit_trace_ids(episode)
        rows, _ = audit.CF.episode_states(str(episode))
        live = sorted((r for r in rows if not r["replayed"]), key=lambda r: int(r["request_index"]))
        if rollout["step"] == 1:
            sid = str(rollout["sid"])
            keyed = {rids[row["request_index"]]: b1_values[1, sid, row["request_index"]]
                     for row in live if row["request_index"] in rids}
            episode_sums.append((sid, sum(keyed.values()), rollout["advantage"]))
            if frozen is not None:
                task = f'{rollout["suite"]}:{int(rollout["task_id"])}'
                config = source["source_config"]
                result = {**rollout, "diagnostics": {"host_final_success": bool(rollout["success"]),
                                                      "termination_reason": rollout["termination"]}}
                reward = audit.PC.advantage_return(result, config["false_finish_reward"])
                values = frozen.score_rows(live, task)
                next_values = frozen.next_values_same_t(live, task) if frozen.same_t is not None else None
                gae = audit.PC.request_advantages([(r["request_index"], v) for r, v in zip(live, values)],
                                                  reward, config["gae_lambda"], next_values)
                raw_frozen.extend(v for idx, v in gae.items() if idx in rids)
        events, _, _ = audit._finish_events(episode)
        by_index = {int(r["request_index"]): r for r in live}
        solved = audit.GC.first_stably_solved_pos(live, bool(rollout["success"]))
        for i, row in enumerate(live):
            index = int(row["request_index"])
            key = (int(rollout["step"]), str(rollout["sid"]), index)
            finish = "none"
            if i == len(live) - 1 and rollout["termination"] == "agent_finished":
                finish = "accepted_finish" if rollout["success"] else "false_finish"
            elif "reject" in events.get(index, ()):
                finish = "rejected_finish"
            if key in mask:
                raise ValueError(f"Repeated live B1 request {key}")
            observed = {"row": row, "meta": {"called_finish": finish != "none", "finish_type": finish},
                        "is_lingering_solved": solved is not None and i >= solved and finish != "accepted_finish"}
            mask[key] = audit._is_pure_perception(observed)
            requests[key].update(start_group=rollout["start_group"], start_id=rollout["start_id"],
                                 suite=rollout["suite"], task_id=rollout["task_id"], seed=rollout["seed"],
                                 phase=row["phase"], req_type=row["req_type"], pure_perception=mask[key],
                                 event_category=audit._classify_event_category(observed, by_index.get(index + 1)))

    # PHYS_COTRAIN logs ema_std(None, observed) after the first round. The prior
    # used to scale that round is recoverable from its logged response-keyed sums.
    first, = [r for r in audit._read_jsonl(metric_path) if r["step"] == 1 and "cocritic/sigma" in r]
    decay = audit.CC.ema_std(1.0, 0.0)
    observed = first["cocritic/adv_std"]
    post = first["cocritic/sigma"]
    matched_sums = [(sid, raw, logged) for sid, raw, logged in episode_sums if isinstance(logged, (int, float))]
    if frozen is not None:
        sigma0 = audit._std(raw_frozen) if raw_frozen else 1.0
        sigma0 = sigma0 if sigma0 and math.isfinite(sigma0) else 1.0
        sigma_source.update(method="frozen_critic_round1", round1_scored_requests=len(raw_frozen))
    else:
        informative = [s for s in matched_sums if s[2] != 0]
        sigma_source = {"method": "round1_logged_B1_response_keyed_sum"}
        sigma0 = None
        if informative:
            sid, raw, logged = max(informative, key=lambda s: abs(s[2]))
            sigma0 = raw / logged
            sigma_source.update(anchor_sid=sid, anchor_unscaled_sum=raw, anchor_logged_advantage=logged)
    sigma_source["episodes_with_logged_advantage"] = len(matched_sums)
    sigma_error = None
    if sigma0 is None or not math.isfinite(sigma0) or sigma0 <= 0:
        sigma_error = "Could not recover a positive prior sigma for round 1 from logged B1 sums."
    else:
        sigma_source["max_abs_logged_advantage_error"] = max(
            (abs(raw / sigma0 - logged) for _, raw, logged in matched_sums), default=None)
        if frozen is None and any(not math.isclose(raw / sigma0, logged, rel_tol=1e-5, abs_tol=1e-5)
                                  for _, raw, logged in matched_sums):
            sigma_error = "Round-one response-keyed B1 sums disagree with logged advantages."
    if mask.keys() != requests.keys():
        raise ValueError("Live request identities in the B1 traces and the credit table differ")
    true_raw, false_raw, paired, controls = {}, {}, {}, {"pa_gigpo_v1_b1": b1_values}
    for mode in ("boot", "mc"):
        arm = "c1" if mode == "boot" else "b2"
        false_values = {"A_step": {}, "A_final": {}}
        with (audit_dir / f"03_baselines_{mode}_perc_false.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["aggregation"] == "raw_loro":
                    key = (int(row["step"]), row["sid"], int(row["request_index"]))
                    if (row["anchor"], int(row["M"])) != (requests[key]["anchor_perc_false"], requests[key]["M_perc_false"]):
                        raise ValueError(f"{key}: inconsistent false-anchor membership in the {mode} export")
                    false_values["A_step"][key] = float(row["micro"])
                    false_values["A_final"][key] = float(row["combined"])
                    requests[key][f"{arm}_perc_false_A_step"] = false_values["A_step"][key]
                    requests[key][f"{arm}_perc_false_A_final"] = false_values["A_final"][key]
        if false_values["A_step"].keys() != mask.keys():
            raise ValueError(f"The {mode}/false CSV and live B1 request sets differ")
        controls[f"v2_{mode}_raw_loro_pfalse"] = false_values["A_final"]
        true_raw[mode] = {"unscaled": {}}
        false_raw[mode] = {"unscaled": {}}
        paired[mode] = {}
        for field in ("A_step", "A_final"):
            enabled = {k: r[f"{arm}_{field}"] for k, r in requests.items()}
            disabled = false_values[field]
            enabled_stats = _component(enabled, mask)
            disabled_stats = _component(disabled, mask)
            true_raw[mode]["unscaled"][field] = enabled_stats
            false_raw[mode]["unscaled"][field] = disabled_stats
            changes = _paired_perception(enabled, disabled, mask, requests)
            on, off = (stats["pure_perception_abs_mass_share"] for stats in (enabled_stats, disabled_stats))
            changes["abs_mass_share_delta_pp"] = 100 * (on - off) if on is not None and off is not None else None
            paired[mode][field] = changes
    historical, discrepancies = None, {}
    if sigma_error is None:
        controls_scaled = {name: _scaled_perception(values, mask, sigma0, audit) for name, values in controls.items()}
        for name, measured in controls_scaled.items():
            for field in PERC_FIELDS:
                expected, actual = archived[name][field], measured[field]
                if expected != actual and (expected is None or actual is None
                                           or not math.isclose(expected, actual, rel_tol=1e-8, abs_tol=1e-8)):
                    discrepancies[f"{name}.{field}"] = {"archived": expected, "reconstructed": actual}
        if not discrepancies:
            historical = {k: controls_scaled["pa_gigpo_v1_b1"][k] for k in PERC_FIELDS}
            for mode, values in combined.items():
                true_raw.setdefault(mode, {}).update(_scaled_perception(values, mask, sigma0, audit))
            for mode in false_raw:
                false_raw[mode].update(controls_scaled[f"v2_{mode}_raw_loro_pfalse"])
    return {
        "true_raw_loro": true_raw, "false_raw_loro": false_raw, "true_minus_false": paired,
        "historical_b1_check": historical, "scaled_control_discrepancies": discrepancies,
        "sigma_error": sigma_error,
        "trace_sources": {"run": run, "rollouts_file": str(rollout_path), "metrics_file": str(metric_path),
                          "rollouts_sha256": source["rollouts_sha256"], "metrics_sha256": source["metrics_sha256"],
                          "mask_sha256": hashlib.sha256(json.dumps(sorted(mask.items())).encode()).hexdigest(),
                          "round1_sigma_source": sigma_source, "round1_sigma_before": sigma0, "round1_sigma_after": post,
                          "round1_observed_std": observed, "sigma_ema_decay": decay},
        "status": "checked_against_archived_b1" if historical is not None else "unscaled_complete_scaled_control_unavailable",
    }, rollouts


def collect(audit_dir, with_traces=False, roots=(), round1_critic=False, request_csv=None):
    manifest = json.loads((audit_dir / "manifest.json").read_text())
    summary = json.loads((audit_dir / "summary.json").read_text())
    report, combined, requests = compute_details(audit_dir, manifest)
    source = manifest["data_sources"]["Arm_B1"]
    expected_sids = set(source["rollout_sids"])
    if (any(sid not in expected_sids for _, sid, _ in combined["boot"])
            or {step for step, _, _ in combined["boot"]} != set(source["steps_analyzed"])):
        raise ValueError("Step 0 CSV request identities differ from the Arm_B1 manifest")
    archived_scale = summary["task_0_3_four_way_aggregation"]["perc_true_boot"]["modes"]["raw_loro"]
    if (report["n_requests"] != archived_scale["A_step"]["n"]
            or round(report["scale"]["boot"]["std_A_step"], 6) != archived_scale["A_step"]["std"]
            or round(report["scale"]["boot"]["mean_abs_A_step"], 6) != archived_scale["mean_abs_A_step"]):
        raise ValueError("Step 0 true/raw Boot request counts or scale differ between CSV and summary")
    stability = summary["task_0_6_stability_and_gradients"]
    archived = {name: {k: stability["tier1"][name][k] for k in PERC_FIELDS} for name in ARCHIVED_SCHEMES}
    perception = {
        "definition": "live request with req_perc > 0, req_phys == 0 and no called finish",
        "absolute_mass_denominator": "sum of |A_final / prior scheme sigma| across all live requests",
        "unscaled_components": "A_step and A_final before division by prior sigma; each absolute share uses its own all-request sum.",
        "causality_violations_report01": summary["task_0_1_perc_called"]["causality_violations"],
        "archived": archived, "true_raw_loro": None, "false_raw_loro": None, "status": "requires_B1_episode_traces",
    }
    inputs = ["manifest.json", "summary.json", "03_baselines_boot_perc_true.csv", "03_baselines_mc_perc_false.csv"]
    group_audit, request_csv_info, key_signs = None, None, None
    if with_traces:
        from scripts import step0_offline_audit as audit

        critic_info = manifest["critic_by_arm"]["Arm_B1"] if round1_critic else None
        traced, rollouts = _read_trace_perception(audit_dir, source, roots, combined, archived, requests, critic_info)
        perception.update(traced)
        group_audit = verify_rollout_group_scopes(rollouts, requests, source["steps_analyzed"], audit.PC.SKIP_VERDICTS)
        key_signs = _key_request_signs(requests)
        inputs.append("03_baselines_boot_perc_false.csv")
        if request_csv is not None:
            with request_csv.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(next(iter(requests.values()))))
                writer.writeheader()
                writer.writerows(requests[key] for key in sorted(requests))
            request_csv_info = {"path": str(request_csv.resolve()), "rows": len(requests), "sha256": _sha256(request_csv)}
    tier2 = stability["tier2"]
    return {
        **report, "schema": "phase1-freeze-evidence/v2", "audit_dir": str(audit_dir),
        "run_name": source["run_name"],
        "source_sha256": {name: _sha256(audit_dir / name) for name in inputs},
        "rollout_group_audit": group_audit, "request_csv": request_csv_info, "key_request_signs": key_signs,
        "tier1_perception": perception,
        "gradient_evidence": {"source": "task_0_6_stability_and_gradients.tier2",
                              "archived_tier2_executed": tier2["executed"],
                              "archived_reason": tier2.get("reason"),
                              "true_raw_loro_gradient_norms": {mode: {"micro": None, "macro": None}
                                                               for mode in ("boot", "mc", "gae")},
                              "true_raw_loro_micro_gradient_norm_share": {"boot": None, "mc": None, "gae": None},
                              "reason": "The archived Tier 2 scheme set excludes true/raw_loro."},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--with-traces", action="store_true", help="join B1 episode logs for scaled perception credit")
    parser.add_argument("--round1-critic", action="store_true",
                        help="compute the initial scale with the archived frozen physics critic on round 1 (CPU)")
    parser.add_argument("--workspace-root", action="append", default=[], type=Path, help="additional B1 archive root")
    parser.add_argument("--out", type=Path, help="write a new JSON file (default: print to stdout)")
    parser.add_argument("--request-csv", type=Path, help="write the paired requests with trace event and group identities")
    args = parser.parse_args()
    if (args.round1_critic or args.request_csv) and not args.with_traces:
        parser.error("--round1-critic and --request-csv require --with-traces")
    report = collect(args.audit_dir.resolve(), args.with_traces, args.workspace_root, args.round1_critic, args.request_csv)
    output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            print(output, file=f)
    else:
        print(output)


if __name__ == "__main__":
    main()
