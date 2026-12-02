import csv
import json

import pytest

from scripts import phase1_freeze_metrics as freeze
from scripts import step0_offline_audit as audit
from test_step0_credit import _round


@pytest.fixture
def raw_group_archive():
    rollouts, requests = [], {}
    # Groups 0 and 1 sample the very same start. Label 0 recurs in round 2,
    # where only the fourth trajectory is eligible to contribute credit.
    for step, group in ((1, 0), (1, 1), (2, 0)):
        for i in range(4):
            sid = f"{step}-{group}-{i}"
            valid = step == 1 or i == 3
            rollouts.append({"step": step, "start_group": group, "suite": "goal", "task_id": 3,
                             "seed": 11, "start_id": "same-start", "sid": sid,
                             "full_completion_tokens": int(valid), "verdict": "success"})
            if valid:
                scope = ["group", [step, group, "goal", 3, 11]] if step == 1 else ["ep", i]
                requests[step, sid, 1] = {"anchor": json.dumps([scope, "goal0", "pre_grasp", 0, 1, 2]),
                                           "anchor_perc_false": json.dumps([scope, "goal0", "pre_grasp", 0, 2]),
                                           "M": 4 if step == 1 else 1, "M_perc_false": 4 if step == 1 else 1}
    return rollouts, requests


def test_group_scope_checks_round_labels_and_single_eligible_fallback(raw_group_archive):
    result = freeze.verify_rollout_group_scopes(*raw_group_archive, [1, 2], set())
    assert result["n_groups"] == 3 and result["n_distinct_sids"] == 12
    assert result["n_eligible_sids"] == result["n_checked_requests"] == 9
    assert result["n_checked_anchors_by_perc"] == {"true": 3, "false": 3}
    assert result["episode_scope_fallback_requests"] == 1
    assert result["start_group_labels_reused_across_rounds"] == 1


@pytest.mark.parametrize(("problem", "message"), [
    ("mixed_scope", "scope mismatch"), ("mixed_false_only", "perc=false anchor scope mismatch"),
    ("fallback_slot", "scope mismatch"),
    ("duplicate_sid", "repeated rollout identity"), ("different_start", "one task, seed and start"),
    ("incomplete_group", "four SIDs"),
])
def test_rollout_group_audit_rejects_mismatches(raw_group_archive, problem, message):
    rollouts, requests = raw_group_archive
    if problem == "mixed_scope":
        requests[1, "1-0-0", 1] = requests[1, "1-1-0", 1]
    elif problem == "mixed_false_only":
        requests[1, "1-0-0", 1]["anchor_perc_false"] = requests[1, "1-1-0", 1]["anchor_perc_false"]
    elif problem == "fallback_slot":
        requests[2, "2-0-3", 1]["anchor"] = json.dumps([["ep", 0], "goal0", "pre_grasp", 0, 1, 2])
    elif problem == "duplicate_sid":
        rollouts[-1]["sid"] = rollouts[0]["sid"]
    elif problem == "different_start":
        rollouts[0]["seed"] = 12
    else:
        rollouts.pop()
    with pytest.raises(ValueError, match=message):
        freeze.verify_rollout_group_scopes(rollouts, requests, [1, 2], set())


@pytest.fixture
def archive(tmp_path):
    spec = audit.GC.DEFAULT_GIGPO_SPEC
    source = {"steps": {s: _round(s, scale=s) for s in range(1, 5)}, "gigpo_spec": spec}
    for step, batch in source["steps"].items():
        split_at = {1: 2, 2: 2, 3: 3, 4: 4}[step]
        for slot, episode in batch["ep_records"].items():
            for row in episode["rows"]:
                row["f"]["perc_called"] = int(slot >= split_at)
    # One singleton in round 2, but repeated visits to the same anchor in round 1.
    source["steps"][2]["ep_records"][0]["rows"][1]["phase"] = "solved"
    for use_perc, mode in ((True, "boot"), (False, "mc")):
        path = tmp_path / f"03_baselines_{mode}_perc_{str(use_perc).lower()}.csv"
        audit._analyze_four_way_aggregation(source, use_perc, mode, path)
    return source, {"resolved_wave1_credit_parameters": {"B1": spec}}


def test_true_raw_reconstruction_matches_production(archive, tmp_path):
    source, manifest = archive
    stats, combined = freeze.compute(tmp_path, manifest)
    assert stats["n_requests"] == 20
    for mode in ("boot", "mc", "gae"):
        spec = {**source["gigpo_spec"], "step_mode": mode, "anchor_include_perc_called": True,
                "agg_mode": "raw_loro"}
        records = audit._evaluate_credit_scheme(source, "gigpo", spec)["records"]
        ref = audit._macro_micro_metrics(records)
        assert combined[mode] == pytest.approx({audit._request_key(r): r["a_final"] for r in records})
        for field in ("std_A_step", "mean_abs_A_step", "mean_abs_A_macro", "corr_macro_micro", "micro_abs_share"):
            assert stats["scale"][mode][field] == pytest.approx(ref[field], abs=1e-6)
        assert stats["scale"][mode]["macro_abs_share"] == pytest.approx(1 - ref["micro_abs_share"], abs=1e-6)
        ratio = ref["mean_abs_A_step"] / ref["mean_abs_A_macro"]
        assert stats["scale"][mode]["micro_to_macro_abs_ratio"] == pytest.approx(ratio, abs=2e-6)
        if mode in ("boot", "mc"):
            for m, expected_n, expected_buckets in ((2, 9, 4), (3, 4, 1), (4, 5, 1)):
                cohort = stats["raw_loro_by_m"][str(m)]
                subset = [r for r in records if r["anchor_M"] == m]
                assert cohort["n_requests"] == len(subset) == expected_n
                assert cohort["n_anchors"] == expected_buckets
                subref = audit._macro_micro_metrics(subset)
                for field in ("std_A_step", "mean_abs_A_step", "micro_abs_share"):
                    assert cohort[mode][field] == pytest.approx(subref[field], abs=1e-6)
                absolute = [abs(r["a_step"]) for r in subset]
                assert cohort[mode]["p95_abs_A_step"] == pytest.approx(audit._quantile(absolute, .95))
                assert cohort[mode]["p99_abs_A_step"] == pytest.approx(audit._quantile(absolute, .99))
                assert cohort[mode]["max_abs_A_step"] == max(absolute)
                extreme = cohort[mode]["max_abs_request"]
                key = (extreme["step"], extreme["sid"], extreme["request_index"])
                observed = {audit._request_key(r): r["a_step"] for r in subset}
                assert extreme["A_step"] == pytest.approx(observed[key])
                assert abs(extreme["A_step"]) == cohort[mode]["max_abs_A_step"]

    assert stats["gae_mc_pearson"] == pytest.approx(audit._pearson(
        [r["a_gae"] for r in records], [r["u_mc"] for r in records]), abs=1e-6)
    boot, gae, mc = (stats["scale"][mode]["std_A_step"] for mode in ("boot", "gae", "mc"))
    assert 4 * boot**2 == pytest.approx(gae**2 + mc**2 + 2 * gae * mc * stats["gae_mc_step_pearson"])
    assert stats["mc_to_boot_step_std_ratio"] == pytest.approx(
        stats["scale"]["mc"]["std_A_step"] / stats["scale"]["boot"]["std_A_step"])
    for mode, tails in stats["m2_boot"].items():
        spec = {**source["gigpo_spec"], "step_mode": "boot", "agg_mode": mode}
        records = audit._evaluate_credit_scheme(source, "gigpo", spec)["records"]
        xs = [r["a_step"] for r in records if r["anchor_M"] == 2]
        assert {k: v for k, v in tails.items() if k != "max_abs_request"} == pytest.approx({
            "n": 9, "std_A_step": audit._std(xs), "p95_abs_A_step": audit._quantile(list(map(abs, xs)), .95),
            "p99_abs_A_step": audit._quantile(list(map(abs, xs)), .99), "max_abs_A_step": max(map(abs, xs)),
        })
        extreme = tails["max_abs_request"]
        assert abs(extreme["A_step"]) == tails["max_abs_A_step"]
    assert stats["raw_vs_v1_boot"]["A_step"]["mean_abs_delta"] > 0


def test_raw_loro_shared_external_rollout_baseline_and_singleton():
    # Two visits by A; B visits twice and C once. A's external baseline is (12 + 4) / 2.
    utilities = {(1, "A", 1): 0., (1, "A", 2): 1., (1, "B", 1): 10., (1, "B", 2): 14., (1, "C", 1): 4.,
                 (1, "A", 3): 20., (1, "A", 4): 30.}
    rows = {}
    for key, utility in utilities.items():
        solitary = key[2] >= 3
        rows[key] = freeze.Credit("solitary" if solitary else "shared", 1 if solitary else 3, 2 if solitary else 5,
                                  utility, 0., 0., 0.)
    for own_shift in (0., 100.):
        values = {key: value + own_shift if key[1] == "A" else value for key, value in utilities.items()}
        micro = freeze._raw_loro(rows, values)
        assert [values[1, "A", req] - micro[1, "A", req] for req in (1, 2)] == [8., 8.]
        assert [micro[1, "A", req] for req in (3, 4)] == [0., 0.]


def test_paired_requests_reproduce_historical_v1_and_sign_changes(archive, tmp_path):
    source, manifest = archive
    stats, combined, requests = freeze.compute_details(tmp_path, manifest)
    v1 = audit._evaluate_credit_scheme(source, "gigpo", source["gigpo_spec"])["records"]
    assert requests.keys() == {audit._request_key(r) for r in v1}
    # Hand-calculated B1: request-equal baselines are 1 and 3 in the two round-one anchors.
    first_round = [(row["b1_A_step"], row["b1_A_final"]) for key, row in sorted(requests.items()) if key[0] == 1]
    assert first_round == [(-.5, -2.), (0., -1.5), (.5, 0.), (-.5, 0.), (.5, 2.)]
    for record in v1:
        key = audit._request_key(record)
        row = requests[key]
        assert row["b1_A_step"] == record["a_step"]
        assert row["b1_A_final"] == record["a_final"]
        assert row["b2_A_final"] == combined["mc"][key]
        for field in ("A_step", "A_final"):
            assert row[f"c1_minus_b1_{field}"] == row[f"c1_{field}"] - row[f"b1_{field}"]
            assert row[f"b2_minus_c1_{field}"] == row[f"b2_{field}"] - row[f"c1_{field}"]
    # The v1 singleton uses the within-episode centered GAE (4 minus 3); raw LORO has no external peer.
    singleton = requests[2, "s2-0", 2]
    assert (singleton["M"], singleton["b1_A_step"], singleton["c1_A_step"], singleton["b2_A_step"]) == (1, 1., 0., 0.)
    assert singleton["c1_vs_b1_A_step_sign_changed"]
    assert not singleton["c1_vs_b1_A_step_strict_reversal"]
    for field in ("A_step", "A_final"):
        count = sum(row[f"c1_vs_b1_{field}_sign_changed"] for row in requests.values())
        assert count / len(requests) == stats["raw_vs_v1_boot"][field]["sign_change_rate"]


@pytest.mark.parametrize("problem", ["duplicate", "missing"])
def test_inconsistent_exports_fail(archive, tmp_path, problem):
    _, manifest = archive
    path = tmp_path / "03_baselines_boot_perc_true.csv"
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    # Alter the first request in a retained aggregation.
    index = next(i for i, row in enumerate(rows) if row[6] == "raw_loro")
    if problem == "duplicate":
        rows.append(rows[index])
    else:
        rows.pop(index)
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(ValueError, match="duplicate|same nonempty request set"):
        freeze.compute(tmp_path, manifest)


def test_changes_distinguish_zero_crossings_from_strict_reversals():
    changes = freeze._changes([-1, 0, 1, 2], [1, -1, 0, 2])
    assert changes == {"mean_abs_delta": 1, "sign_change_rate": .75, "strict_reversal_rate": .25}


def test_tail_maximum_identifies_first_tied_request():
    values = {(2, "A", 3): 4., (1, "Z", 1): 4., (1, "B", 2): -4., (1, "B", 1): .01}
    assert freeze._tails(values)["max_abs_request"] == {
        "step": 1, "sid": "B", "request_index": 2, "request_id": "B:r2", "A_step": -4.,
    }
    assert freeze._tails({})["max_abs_request"] is None
