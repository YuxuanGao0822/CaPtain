import csv
import json
import math

import pytest

from scripts import phase1_freeze_evidence as evidence


def test_event_flip_examples_use_strict_signs_and_stable_request_ids():
    requests = {}
    for idx, before, after in ((4, 1., -3.), (3, -2., 5.), (2, -1., 2.), (1, 0., 7.)):
        requests[1, "A", idx] = {
            "event_category": "accepted_finish", "pure_perception": False, "req_type": "finish",
            "b1_A_step": before, "c1_A_step": after, "b2_A_step": after,
            "b1_A_final": before, "c1_A_final": before, "b2_A_final": before,
        }
    result = evidence._key_request_signs(requests)["accepted_finish"]
    flips = result["b1_to_c1_A_step"]
    assert (flips["sign_changed"], flips["strict_reversals"]) == (4, 3)
    assert flips["negative_to_positive_example"] == {
        "step": 1, "sid": "A", "request_index": 2, "request_id": "A:r2", "before": -1., "after": 2., "delta": 3.,
    }
    assert flips["positive_to_negative_example"]["request_id"] == "A:r4"
    assert flips["max_abs_delta_request"]["request_id"] == "A:r1"
    assert result["b1_to_c1_A_final"]["negative_to_positive_example"] is None
    assert result["b1_to_c1_A_final"]["positive_to_negative_example"] is None


@pytest.mark.parametrize(("use_critic", "wrong_control"), [(False, False), (True, False), (False, True)])
def test_trace_join_replays_archived_controls_and_per_scheme_prior_sigma(tmp_path, monkeypatch, use_critic, wrong_control):
    old = tmp_path / "original"
    run = tmp_path / "archive" / "runs" / "B1"
    rollouts, credits = [], {}
    sigma0 = 0.25

    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    for step, values in ((1, [-2., 0., 0., 2.]), (2, [3., 0., 1., 0.])):
        sid = f"ep{step}"
        episode = run / "episodes" / f"step-{step}" / sid
        (episode / "driver").mkdir(parents=True)
        write_rows(episode / "hidden_request_marks.jsonl",
                   [{"request_index": i, "call_index": i, "goal_states": {}, "t_s": i} for i in range(5)])
        write_rows(episode / "driver/requests.jsonl",
                   [{"index": i, "response_id": str(1 if i == 3 else i), "replayed": i == 0} for i in range(5)])
        write_rows(episode / "calls.jsonl",
                   [{"call_index": i + 1, "name": "move_to" if i == 2 else "segment", "success": True,
                     "consumes_action": i == 2} for i in range(5)])
        (episode / "result.json").write_text(json.dumps({"action_requests": 1, "tool_requests": 4}))
        write_rows(episode / "finish_attempts.jsonl", [{"t_s": 3.5, "source": "agent", "verdict": "reject"}])
        # Request 3 replaces request 1 under the same response ID in the logged episode sum.
        rollouts.append({"step": step, "sid": sid, "episode_dir": str(old / sid), "full_completion_tokens": 4,
                         "verdict": "success", "termination": "agent_finished", "success": True,
                         "suite": "goal", "task_id": 1, "seed": 4, "start_group": 0, "start_id": "goal4",
                         "advantage": sum(values[1:]) / sigma0})
        credits.update({(step, sid, i): value for i, value in enumerate(values, 1)})
    write_rows(run / "rollouts.jsonl", rollouts)
    # PHYS_COTRAIN stores the observed std as round one's post-update EMA.
    write_rows(run / "metrics.jsonl", [{"step": 1, "cocritic/sigma": 2., "cocritic/adv_std": 2.}])
    source = {"run_name": run.name, "primary_dir": str(old),
              "source_config": {"workspace": str(old), "false_finish_reward": 0., "gae_lambda": 1.},
              "steps_analyzed": [1, 2], "rollouts_file": str(old / "rollouts.jsonl"),
              "rollouts_sha256": evidence._sha256(run / "rollouts.jsonl"),
              "metrics_sha256": evidence._sha256(run / "metrics.jsonl")}

    audit_dir = tmp_path / "runs" / "step0" / "audit"
    audit_dir.mkdir(parents=True)
    second_sigma = 0.9 * sigma0 + 0.1 * math.sqrt(2)
    total_mass = 4 / sigma0 + 4 / second_sigma
    expected_share = round((2 / sigma0 + 3 / second_sigma) / total_mass, 6)
    expected_signed = (-2 / sigma0 + 3 / second_sigma) / 2
    controls = {}
    for name, label, aggregation, sign in (
        ("boot_perc_true", "pa_gigpo_v1_b1", "request_equal", 1),
        ("boot_perc_false", "v2_boot_raw_loro_pfalse", "raw_loro", 1),
        ("mc_perc_false", "v2_mc_raw_loro_pfalse", "raw_loro", -1),
    ):
        with (audit_dir / f"03_baselines_{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "sid", "request_index", "aggregation", "anchor", "M", "micro", "combined"])
            for key, value in credits.items():
                micro = 0.0 if (key[0], key[2]) == (2, 1) else sign
                writer.writerow([*key, aggregation, '[["ep", 0], "a"]', 1, micro, sign * value])
        controls[label] = {"pure_perception_requests": 2, "pure_perception_request_share": 0.25,
                           "pure_perception_abs_mass_share": expected_share,
                           "pure_perception_mean_signed_A": sign * expected_signed}

    doubled = {k: 2 * a for k, a in credits.items()}
    requests = {
        k: {"b1_A_final": a, "c1_A_final": a, "b2_A_final": doubled[k], "b1_A_step": 0.,
            "c1_A_step": -1. if k[2] == 1 else 0., "b2_A_step": 1. if k[2] == 1 else 0.,
            "anchor": '[["ep", 0], "b"]', "anchor_perc_false": '[["ep", 0], "a"]', "M_perc_false": 1}
        for k, a in credits.items()
    }
    if wrong_control:
        controls["pa_gigpo_v1_b1"]["pure_perception_abs_mass_share"] = 0.01
    critic_info = None
    if use_critic:
        class Frozen:
            same_t = None

            def score_rows(self, rows, task):
                assert task == "goal:1"
                return [1., 1., 0.5, 0.5]  # lambda=1, reward=1 -> GAE [0, 0, .5, .5]

        monkeypatch.setattr(evidence, "_round1_frozen_critic", lambda *args: (Frozen(), {}))
        critic_info = {"path": "fixture"}
    result, source_rows = evidence._read_trace_perception(audit_dir, source, [tmp_path], {"boot": credits, "mc": doubled},
                                                         controls, requests, critic_info)
    boot = result["true_raw_loro"]["boot"]
    assert source_rows == rollouts
    step, final = boot["unscaled"]["A_step"], boot["unscaled"]["A_final"]
    assert (step["pure_perception_requests"], step["n_requests"], step["pure_perception_request_share"]) == (2, 8, .25)
    assert (step["pure_perception_abs_mass"], step["all_requests_abs_mass"], step["pure_perception_abs_mass_share"]) == (2., 2., 1.)
    assert (step["pure_perception_mean_signed_A"], step["pure_perception_negative_rate"]) == (-1., 1.)
    assert (final["pure_perception_abs_mass"], final["all_requests_abs_mass"], final["pure_perception_abs_mass_share"]) == (5., 8., .625)
    assert (final["pure_perception_mean_signed_A"], final["pure_perception_negative_rate"]) == (.5, .5)
    change = result["true_minus_false"]["boot"]["A_step"]
    assert change["mean_signed_A_delta"] == -1.5
    assert change["start_groups_with_pure_requests"] == change["start_groups_mean_signed_A_decreased"] == 2
    assert change["abs_mass_share_delta_pp"] == pytest.approx(100 * 6 / 7)
    assert (change["nonnegative_to_negative"], change["negative_to_nonnegative"], change["negative_rate_delta_pp"]) == (2, 0, 100.)
    signs = evidence._key_request_signs(requests)
    assert signs["accepted_finish"]["b1_to_c1_A_final"]["n"] == 2
    assert signs["all_pure_perception"]["b1_to_c1_A_step"]["sign_changed"] == 2
    assert signs["all_pure_perception"]["c1_to_b2_A_step"]["strict_reversals"] == 2
    if wrong_control:
        assert result["status"] == "unscaled_complete_scaled_control_unavailable"
        assert result["scaled_control_discrepancies"]["pa_gigpo_v1_b1.pure_perception_abs_mass_share"]["archived"] == .01
        assert result["historical_b1_check"] is None
        return
    assert result["status"] == "checked_against_archived_b1"
    assert boot["pure_perception_negative_rate"] == 0.5
    assert boot["pure_perception_negative_abs_mass_share_of_all_abs_A"] == round(2 / sigma0 / total_mass, 6)
    assert boot["rounds"][1]["sigma_before"] == pytest.approx(second_sigma)
    assert result["true_raw_loro"]["mc"]["rounds"][1]["sigma_before"] == pytest.approx(0.9 * sigma0 + 0.2 * math.sqrt(2))
    assert result["false_raw_loro"]["mc"]["pure_perception_mean_signed_A"] == pytest.approx(-expected_signed)
    sigma_source = result["trace_sources"]["round1_sigma_source"]
    if use_critic:
        assert sigma_source["round1_scored_requests"] == 4
    else:
        assert sigma_source["anchor_unscaled_sum"] == 2.0
        assert sigma_source["anchor_logged_advantage"] == 8.0
    assert result["trace_sources"]["round1_sigma_before"] == sigma0


@pytest.mark.parametrize("archived_ensemble", [True, False])
def test_round1_relocation_preserves_archived_checkpoint_choice(tmp_path, monkeypatch, archived_ensemble):
    from scripts import step0_offline_audit as audit

    original = tmp_path / "original" / "critic"
    relocated = tmp_path / "relocated" / "critic"
    ensemble, mlp = audit.PC.CRITIC_FILES
    for directory in (original, relocated):
        directory.mkdir(parents=True)
        (directory / "feature_spec.json").write_text("{}")
        (directory / mlp).write_bytes(b"mlp")
    # The first location would load the other model even though its MLP and spec match.
    ((relocated if archived_ensemble else original) / ensemble).write_bytes(b"ensemble")
    info = {"path": str(original), "file_sha256": {p.name: evidence._sha256(p) for p in relocated.iterdir()}}
    config = {"critic_dir": str(original), "workspace": str(original.parent)}
    monkeypatch.setattr(audit.PC, "FrozenCritic", lambda directory: directory)
    selected, source = evidence._round1_frozen_critic(info, config, [relocated.parent], audit)
    assert selected == relocated
    assert set(source["file_sha256"]) == {"feature_spec.json", ensemble if archived_ensemble else mlp}
