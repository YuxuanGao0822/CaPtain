import csv
import json

import pytest

from scripts import step0_offline_audit as audit


def _round(step, scale=1.0):
    episodes = {}
    for i in range(4):
        n = 2 if i == 0 else 1
        rows = []
        for t in range(1, n + 1):
            sid = f"s{step}-{i}"
            rows.append({
                "request_index": t, "phase": "pre_approach", "active_goal": "g",
                "f": {"eef_tgt_dist": 0.2, "norm_dist": 0.8, "held": 0},
                "req_type": "move", "req_phys": 1, "req_phys_bad": 0, "req_perc": 0,
                "_audit": {"step": step, "sid": sid, "v_co": 0.2, "v_frozen": 0.2, "v_reference": 0.2,
                           "reference_critic_step": 12,
                           "finish_type": "none", "called_finish": False, "host_success": False,
                           "v_next_same_t": 0.3 if t < n else None, "delta_v_same_t": 0.1},
            })
        episodes[i] = {
            "task_key": "libero_goal:0", "rows": rows, "imm": None, "ret": scale * i,
            "total_return": scale * i, "adv_gae": {t: scale * (i + t) for t in range(1, n + 1)},
            "host_success": False, "agent_finished": False,
            "rids": {t: f"{sid}:{t}" for t in range(1, n + 1)},
        }
    return {"step": step, "ep_records": episodes, "n_slots": 4, "group_keys": [0] * 4, "sigma": 1.0}


def test_audit_four_way_request_table(tmp_path):
    out = tmp_path / "baselines.csv"
    source = {"steps": {1: _round(1)}, "gigpo_spec": audit.GC.DEFAULT_GIGPO_SPEC}
    result = audit._analyze_four_way_aggregation(source, False, "gae", out)
    with out.open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 5 * 4
    first = {r["aggregation"]: r for r in table if r["sid"] == "s1-0" and r["request_index"] == "1"}
    assert float(first["request_equal"]["baseline"]) == pytest.approx((1+2+2+3+4)/5)
    assert float(first["raw_loro"]["baseline"]) == pytest.approx((2+3+4)/3)
    assert float(first["shrunk_loro"]["micro"]) == pytest.approx(0.75 * (1-3))
    assert result["invariant_checks"]["external_baseline_violations"] == 0
    assert result["visit_count_distribution"] == {"1": 3, "2": 1}
    assert result["modes"]["raw_loro"]["key_state_m_ge2_coverage"]["place"]["m1_rate"] is None


def test_pooled_arms_and_standardization_do_not_share_rounds():
    spec = {"agg_mode": "shrunk_loro", "step_mode": "boot"}
    earlier = _round(1)
    alone = audit._evaluate_credit_scheme({"steps": {1: earlier}}, "gigpo", spec, "std_blend")
    other_arm = _round(1, scale=100)
    pooled = audit._evaluate_credit_scheme({"steps": {1: earlier, 1001: other_arm}}, "gigpo", spec, "std_blend")
    assert [r["u_step"] for r in alone["records"]] == [r["u_step"] for r in pooled["records"][:5]]
    assert pooled["records"][5]["sigma_step"] == other_arm["sigma"]
    het = audit._anchor_heterogeneity_stats(pooled)
    assert het["anchor_m_counts"]["4"] == 2
    assert het["reference_critic_steps"] == [12]
    assert het["within_anchor_std_v_reference"]["n"] == 2
    # A z-scored blend in each round has zero mean regardless of the MC/GAE units.
    assert sum(r["u_step"] for r in alone["records"]) == pytest.approx(0, abs=1e-12)
    assert [r["a_gae"] for r in alone["records"]] == [1, 2, 2, 3, 4]


def test_terminal_residual_is_not_a_good_physical_transition():
    evaluated = audit._evaluate_credit_scheme({"steps": {1: _round(1)}}, "gigpo", {"agg_mode": "raw_loro"})
    stats = audit._macro_micro_metrics(evaluated["records"])
    # Several failed episodes have negative macro credit but only one qualifying
    # request has a real successor. It is a move rather than a grasp.
    assert stats["good_progress_in_failed_ep"]["n"] == 1
    assert stats["good_grasp_in_failed_ep"]["n"] == 0
    assert stats["good_grasp_in_failed_ep"]["final_sign_flip_to_pos_rate"] is None
    assert stats["A_step_by_request_completion_tokens"]["missing"]["n"] == 5


def test_wave1_uses_manifest_credit_parameters_and_masks():
    m1 = {"stratified_finish_sampling": True, "solved_suffix_credit": False}
    b3 = {**m1, "gigpo_spec": {"omega": 0}}
    b1 = {**m1, "gigpo_spec": {"gamma": 0.81, "mc_blend": 0.15, "omega": 0.7, "singleton": "zero"}}
    params = audit._wave1_credit_specs({"solved_suffix_credit": False}, b3, b1)
    result = audit._analyze_four_way_aggregation({"steps": {1: _round(1)}, "gigpo_spec": params["B1"]}, True, "boot")
    rows = result["_evals"]["request_equal"]["records"]
    for r in rows:
        assert r["u_step"] == pytest.approx(0.85 * r["a_gae"] + 0.15 * r["u_mc"])
        assert r["a_final"] == pytest.approx(r["a_macro"] + 0.7 * r["a_step"])
    assert params["B1"]["gamma"] == 0.81
    assert params["A"] == {"solved_suffix_credit": False, "gamma": 0.81}
    with pytest.raises(audit.AuditDataError, match="M1-only"):
        audit._wave1_credit_specs({"solved_suffix_credit": False}, b1, b3)
    with pytest.raises(audit.AuditDataError, match="scope"):
        audit._wave1_credit_specs({"solved_suffix_credit": True}, b3, {**b1, "gigpo_spec": {"scope": "task"}})


def test_historical_official_solved_mask_is_optional():
    step = _round(1)
    episode = step["ep_records"][0]
    episode["host_success"] = episode["agent_finished"] = True
    episode["rows"][-1]["f"]["all_sat"] = 1
    def finish_credit(enabled):
        ev = audit._evaluate_credit_scheme({"steps": {1: step}}, "official_captain",
                                           {"solved_suffix_credit": enabled, "gamma": 0.9})
        return ev["records"][1]
    enabled, disabled = finish_credit(True), finish_credit(False)
    assert enabled["a_final"] == enabled["a_step"] == enabled["a_macro"] == 0
    assert disabled["a_final"] == pytest.approx(disabled["a_step"] + disabled["a_macro"])
    assert disabled["a_macro"] != 0


def test_completion_lengths_from_archived_request_metadata(tmp_path):
    sample = tmp_path / "rollout.json"
    sample.write_text(json.dumps({"requests": [{"response_id": "selected", "completion_len": 12},
                                              {"response_id": "not-selected", "completion_len": 5},
                                              {"response_id": "empty", "completion_len": 0},
                                              {"response_id": "failed", "status": 503}],
                                  "training_requests": [{"request_index": 1}]}))
    assert audit._completion_lengths(None, sample) == {"selected": 12, "not-selected": 5, "empty": 0}
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"requests": [{"response_id": "from-raw", "token_ids": [71, 80]}]}))
    assert audit._completion_lengths(raw, sample) == {"from-raw": 2}


def test_empty_solved_exports_keep_the_schema(tmp_path):
    scored = {"steps": {1: _round(1)}}
    for ep in scored["steps"][1]["ep_records"].values():
        for row in ep["rows"]:
            row["_audit"]["termination"] = "request_cap_exhausted"
    evaluated = audit._evaluate_credit_scheme(scored, "gigpo", {"agg_mode": "request_equal"})
    summary = audit._analyze_finish_credit(scored, evaluated, evaluated, tmp_path)
    assert summary["total_episodes"] == 4 and summary["solved_requests_exported"] == 0
    assert (tmp_path / "02_solved_requests_table.jsonl").read_text() == ""
    with (tmp_path / "02_solved_requests_table.csv").open() as fh:
        reader = csv.DictReader(fh)
        assert {"request_id", "V_t", "anchor_baseline", "A_final"} <= set(reader.fieldnames)
        assert list(reader) == []
