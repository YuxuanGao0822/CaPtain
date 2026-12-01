"""PA-GiGPO (arXiv:2505.10978 embodied adaptation) & M1 decoupled termination credit tests.

Runs under pytest (`CUDA_VISIBLE_DEVICES= python -m pytest -q rl/tests/test_gigpo_credit.py`)
or directly (`python rl/tests/test_gigpo_credit.py`).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import critic_cotrain as CC  # noqa: E402
import env_server as env  # noqa: E402
import fresh_run as FR  # noqa: E402
import gigpo_credit as GC  # noqa: E402
import physics_critic as PC  # noqa: E402
import raw_request_training as RRT  # noqa: E402
import train as T  # noqa: E402


def _write_episode(d: Path, eef_zs: list[float], *, all_sat_from: int | None = None) -> None:
    d.mkdir(parents=True)
    marks, calls, reqs = [], [], []
    for t, z in enumerate(eef_zs, start=1):
        sat = all_sat_from is not None and t >= all_sat_from
        goal = {
            "satisfied": sat,
            "target_position_m": [0.5, 0.0, 0.02],
            "destination_position_m": [0.6, 0.1, 0.02],
            "distance_to_goal": 0.0 if sat else 0.14,
            "progress_kind": "object",
        }
        marks.append({
            "request_index": t, "call_index": t - 1, "eef": [0.5, 0.0, z],
            "goal_states": {"g0": goal}, "objects": {"bowl": [0.5, 0.0, 0.02]},
            "environment_step": 10 * t,
        })
        calls.append({
            "call_index": t, "name": "move_to", "arguments": {"gripper": "open"},
            "success": True, "consumes_action": True,
        })
        reqs.append({"index": t, "response_id": f"{d.name}-r{t}"})
    for name, rows in (("hidden_request_marks.jsonl", marks), ("calls.jsonl", calls)):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "driver").mkdir()
    (d / "driver" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))


def _write_critic(d: Path, features: list[str], tasks=("libero_goal:4",), seed: int = 0) -> None:
    torch.manual_seed(seed)
    d.mkdir(parents=True)
    spec = {
        "feature_version": PC.cf.FEATURE_VERSION, "features": list(features),
        "mean": [0.0] * len(features), "std": [1.0] * len(features),
        "clip": 10, "task_vocab": list(tasks),
    }
    (d / "feature_spec.json").write_text(json.dumps(spec))
    net, _ = PC.mlp(len(features) + len(tasks))
    torch.save({"arch": {"in_dim": len(features) + len(tasks)}, "state_dict": net.state_dict()}, d / "critic_mlp.pt")


def _proxy_record(n_reqs: int, sid: str = "fixed-sid") -> dict:
    reqs = []
    for idx in range(1, n_reqs + 1):
        reqs.append({
            "request_index": idx, "completed": True, "status": 200,
            "prompt_token_ids": [1, 2, idx], "token_ids": [10 + idx, 20 + idx],
            "image_hashes": [], "sampling": dict(RRT.NEUTRAL_SAMPLING),
            "finish_reason": "stop", "response_id": f"rid-{idx}",
        })
    return {"record_format": env.RECORD_FORMAT, "sid": sid, "in_flight": 0, "images": {}, "requests": reqs}


def _row(req_idx: int, phase: str, *, grip_closed: float = 0.0, perc_called: float = 1.0,
         norm_dist: float = 0.8, all_sat: float = 0.0, active_goal: str = "goal_0") -> dict:
    return {
        "request_index": req_idx,
        "phase": phase,
        "active_goal": active_goal,
        "f": {
            "grip_closed": grip_closed,
            "perc_called": perc_called,
            "norm_dist": norm_dist,
            "all_sat": all_sat,
        },
    }


COSTS = {
    "c_act": 0.008, "c_fail": 0.02, "missed_finish_return": 0.25, "exhaust_reward": -0.1,
    "post_success_act": True, "post_success_req": 0.005, "post_success_cap": 0.45,
    "ref": {"libero_goal:*": 2},
}


def test_gigpo_off_is_bit_identical(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    _write_critic(tmp / "critic", ["eef_z", "eef_tgt_dist"])
    frozen = PC.FrozenCritic(tmp / "critic")
    co = CC.CoCritic(tmp / "critic", 8, use_hidden=False)
    spec = [("a", [0.3, 0.2, 0.1], True, "agent_finished"), ("b", [0.3, 0.25, 0.2], False, "request_cap_exhausted")]
    results = []
    for name, zs, ok, term in spec:
        _write_episode(tmp / name, zs, all_sat_from=3 if ok else None)
        results.append({
            "sample_path": "x", "verdict": "segment_success" if ok else "no_progress",
            "episode_dir": str(tmp / name), "suite": "libero_goal", "task_id": 4,
            "diagnostics": {"host_final_success": ok, "termination_reason": term},
        })
    a, ba = CC.physics_only_advantages(co, frozen, results, lam=0.9, sigma=0.7, device="cpu",
                                       false_finish_reward=-0.3, costs=COSTS, group_keys=[0, 0])
    b, bb = CC.physics_only_advantages(co, frozen, results, lam=0.9, sigma=0.7, device="cpu",
                                       false_finish_reward=-0.3, costs=COSTS, group_keys=[0, 0], gigpo_spec=None)
    assert a == b and ba["adv"] == bb["adv"] and "gigpo_stats" not in bb

    # build_training_sample bit-identical when mandatory_request_indices is None
    rec = _proxy_record(12)
    s0 = env.build_training_sample(rec, sid="fixed-sid", max_training_requests=4)
    s1 = env.build_training_sample(rec, sid="fixed-sid", max_training_requests=4, mandatory_request_indices=None)
    assert s0 == s1 and s0["selection_method"] == "uniform_without_replacement"
    assert "mandatory_request_indices" not in s0


def test_in_trajectory_loop_suppression():
    # Episode 0 loops 3 times in identical pre_approach anchor (req 1, 2 redundant -> req 3 breaks out -> req 4 finishes);
    # Episode 1 fails from the same start group.
    rows0 = [
        _row(1, "pre_approach", norm_dist=0.9),
        _row(2, "pre_approach", norm_dist=0.9),
        _row(3, "pre_approach", norm_dist=0.9),
        _row(4, "solved", norm_dist=0.0, all_sat=1.0),
    ]
    rows1 = [
        _row(1, "pre_approach", norm_dist=0.9),
        _row(2, "pre_approach", norm_dist=0.9),
    ]
    # GAE decays earlier stagnant steps by lambda=0.9; MC decays by gamma=0.95
    ep_records = {
        0: {
            "rows": rows0, "task_key": "libero_goal:4",
            "adv_gae": {1: 0.243, 2: 0.270, 3: 0.300, 4: 0.100},
            "imm": None, "ret": 1.0, "total_return": 1.0,
            "host_success": True, "agent_finished": True,
            "rids": {k: f"e0-r{k}" for k in (1, 2, 3, 4)}, "buf_start": 0,
        },
        1: {
            "rows": rows1, "task_key": "libero_goal:4",
            "adv_gae": {1: -0.20, 2: -0.20},
            "imm": None, "ret": -0.1, "total_return": -0.1,
            "host_success": False, "agent_finished": False,
            "rids": {k: f"e1-r{k}" for k in (1, 2)}, "buf_start": 4,
        },
    }
    keyed = [None, None]
    buf = {"adv": [0.0] * 6}
    # Use single-trajectory test (scope="group", only episode 0 in its own fallback) and grouped test
    GC.apply_gigpo_advantages(keyed, buf, ep_records, [0, 0], sigma=1.0,
                              spec={"omega": 1.0, "gamma": 0.95, "step_mode": "boot", "mc_blend": 0.5,
                                    "decouple_solved_suffix": True})
    c0 = ep_records[0]["adv_combined"]
    # Strictly ordered: breakout turn 3 > turn 2 > earliest redundant loop turn 1
    assert c0[3] > c0[2] > c0[1]
    assert buf["gigpo_stats"]["gigpo/active_anchor_groups"] >= 1

    # Pure single-trajectory loop suppression (within ep 0 alone, no group peers): early loop gets A^S < 0, breakout > 0
    ep_solo = {0: dict(ep_records[0], buf_start=0)}
    keyed_s = [None]
    buf_s = {"adv": [0.0] * 4}
    GC.apply_gigpo_advantages(keyed_s, buf_s, ep_solo, None, sigma=1.0,
                              spec={"omega": 1.0, "gamma": 0.95, "step_mode": "mc", "decouple_solved_suffix": False})
    cs = ep_solo[0]["adv_combined"]
    # Step advantages relative to base_gae: cs[k] - adv_gae[k]
    as1 = cs[1] - ep_solo[0]["adv_gae"][1]
    as3 = cs[3] - ep_solo[0]["adv_gae"][3]
    assert as1 < 0.0 and as3 > 0.0


def test_bootstrapped_gigpo_rescues_good_grasp_in_failed_episode():
    # 4 rollouts in same start group at pre_grasp anchor:
    # A (0): good grasp (+0.35), succeeds (R=1.0)
    # B (1): good grasp (+0.35), later drops object and fails (R=-0.1, adv_gae at grasp still +0.25)
    # C (2), D (3): bad grasp (-0.10), fail (R=-0.1)
    def make_rec(idx, adv_grasp, ret, ok):
        return {
            "rows": [_row(1, "pre_grasp", norm_dist=0.5), _row(2, "transport" if idx < 2 else "pre_grasp", norm_dist=0.3 if idx < 2 else 0.5)],
            "task_key": "libero_goal:4",
            "adv_gae": {1: adv_grasp, 2: 0.1 if ok else -0.3},
            "imm": None, "ret": ret, "total_return": ret,
            "host_success": ok, "agent_finished": ok,
            "rids": {1: f"e{idx}-r1", 2: f"e{idx}-r2"}, "buf_start": 2 * idx,
        }

    # Bootstrapped mode
    recs_boot = {0: make_rec(0, 0.35, 1.0, True), 1: make_rec(1, 0.25, -0.1, False),
                 2: make_rec(2, -0.10, -0.1, False), 3: make_rec(3, -0.10, -0.1, False)}
    keyed_b, buf_b = [None] * 4, {"adv": [0.0] * 8}
    GC.apply_gigpo_advantages(keyed_b, buf_b, recs_boot, [0, 0, 0, 0], sigma=1.0,
                              spec={"omega": 1.0, "gamma": 0.95, "step_mode": "boot", "mc_blend": 0.2,
                                    "decouple_solved_suffix": False})

    # Pure MC mode
    recs_mc = {0: make_rec(0, 0.35, 1.0, True), 1: make_rec(1, 0.25, -0.1, False),
               2: make_rec(2, -0.10, -0.1, False), 3: make_rec(3, -0.10, -0.1, False)}
    keyed_m, buf_m = [None] * 4, {"adv": [0.0] * 8}
    GC.apply_gigpo_advantages(keyed_m, buf_m, recs_mc, [0, 0, 0, 0], sigma=1.0,
                              spec={"omega": 1.0, "gamma": 0.95, "step_mode": "mc",
                                    "decouple_solved_suffix": False})

    # In pure MC mode, B's good grasp (req 1) is indistinguishable from C/D's failed grasps at pre_grasp (req 1)
    assert math.isclose(recs_mc[1]["adv_combined"][1], recs_mc[2]["adv_combined"][1], abs_tol=1e-9)
    # In boot mode, B's good grasp gets strictly higher advantage than C/D's failed grasps, and positive A^S > 0!
    base = (1.0 - 0.1 - 0.1 - 0.1) / 4.0
    a_ep_b = -0.1 - base
    a_step_b = recs_boot[1]["adv_combined"][1] - a_ep_b
    assert a_step_b > 0.0
    assert recs_boot[1]["adv_combined"][1] > recs_boot[2]["adv_combined"][1] + 0.20


def test_decoupled_solved_suffix_and_missed_finish():
    # Group of 4 rollouts:
    # ep 0: finished success with 2 lingering solved turns (req 2, 3) + accepted finish (req 4)
    # ep 1: missed finish (solves at req 1, then lingers req 2, 3, never finishes; ret=0.25, imm costs=-0.05)
    # ep 2, 3: failures (ret=-0.1)
    rows0 = [
        _row(1, "pre_grasp", norm_dist=0.5, all_sat=0.0),
        _row(2, "solved", norm_dist=0.0, all_sat=1.0),
        _row(3, "solved", norm_dist=0.0, all_sat=1.0),
        _row(4, "solved", norm_dist=0.0, all_sat=1.0),
    ]
    rows1 = [
        _row(1, "pre_grasp", norm_dist=0.5, all_sat=0.0),
        _row(2, "solved", norm_dist=0.0, all_sat=1.0),
        _row(3, "solved", norm_dist=0.0, all_sat=1.0),
    ]
    rows_fail = [_row(1, "pre_grasp", norm_dist=0.5, all_sat=0.0)]
    ep_records = {
        0: {
            "rows": rows0, "task_key": "libero_goal:0",
            "adv_gae": {1: 0.40, 2: -0.02, 3: -0.01, 4: 0.08},
            "imm": {1: 0.0, 2: -0.005, 3: -0.005, 4: -0.005},
            "ret": 1.0, "total_return": 0.985,
            "host_success": True, "agent_finished": True,
            "rids": {k: f"e0-r{k}" for k in (1, 2, 3, 4)}, "buf_start": 0,
        },
        1: {
            "rows": rows1, "task_key": "libero_goal:0",
            "adv_gae": {1: 0.10, 2: -0.55, 3: -0.65},
            "imm": {1: 0.0, 2: -0.025, 3: -0.025},
            "ret": 0.25, "total_return": 0.20,
            "host_success": True, "agent_finished": False,
            "rids": {k: f"e1-r{k}" for k in (1, 2, 3)}, "buf_start": 4,
        },
        2: {
            "rows": rows_fail, "task_key": "libero_goal:0",
            "adv_gae": {1: -0.30}, "imm": None, "ret": -0.1, "total_return": -0.1,
            "host_success": False, "agent_finished": False,
            "rids": {1: "e2-r1"}, "buf_start": 7,
        },
        3: {
            "rows": rows_fail, "task_key": "libero_goal:0",
            "adv_gae": {1: -0.30}, "imm": None, "ret": -0.1, "total_return": -0.1,
            "host_success": False, "agent_finished": False,
            "rids": {1: "e3-r1"}, "buf_start": 8,
        },
    }
    keyed, buf = [None] * 4, {"adv": [0.0] * 9}
    GC.apply_gigpo_advantages(keyed, buf, ep_records, [0, 0, 0, 0], sigma=1.0,
                              spec={"omega": 1.0, "gamma": 0.95, "step_mode": "boot", "mc_blend": 0.5,
                                    "decouple_solved_suffix": True})
    c0 = ep_records[0]["adv_combined"]
    c1 = ep_records[1]["adv_combined"]
    # 1. Accepted finish() turn (ep 0, req 4) gets strong positive advantage (NOT zeroed!)
    assert c0[4] > 0.7
    # 2. Lingering turns on ep 0 (req 2, 3) get NO positive A^E free ride and stay strictly below accepted finish()
    assert c0[2] < c0[4] - 0.5 and c0[3] < c0[4] - 0.5
    # 3. Missed-finish pre-success solver turn (ep 1, req 1) is protected and strongly positive
    assert c1[1] > 0.5
    # 4. Missed-finish post-success lingering turns (ep 1, req 2, 3) are strongly negative
    assert c1[2] < -0.5 and c1[3] < -0.5
    # 5. Telemetry counts match exact structure
    gs = buf["gigpo_stats"]
    assert gs["gigpo/decoupled_finish_reqs"] == 1
    assert gs["gigpo/decoupled_lingering_reqs"] == 4
    assert gs["gigpo/missed_protected_reqs"] == 1


def test_stratified_horvitz_thompson_unbiased_and_validates(tmp_path=None):
    # 1. Empirical Horvitz-Thompson unbiasedness across 25,000 seeds (SE = sqrt(2 / 25000) = 0.00894; 0.04 > 4.4*SE)
    n_elig, cap = 20, 8
    eligible = [{"request_index": i} for i in range(1, n_elig + 1)]
    mandatory = {5, 20}
    totals = {i: 0.0 for i in range(1, n_elig + 1)}
    mand_hits = {i: 0 for i in mandatory}
    trials = 25000
    for s in range(trials):
        pairs, mand_ids = GC.stratified_select_indices(eligible, cap, seed=s, mandatory_request_indices=mandatory)
        assert len(pairs) == cap and mand_ids == [5, 20]
        for pos, p in pairs:
            rid = eligible[pos]["request_index"]
            totals[rid] += 1.0 / p
            if rid in mand_hits:
                mand_hits[rid] += 1
    assert all(mand_hits[i] == trials for i in mandatory)
    for rid, tot in totals.items():
        mean_w = tot / trials
        assert abs(mean_w - 1.0) < 0.04, f"biased HT weight for req {rid}: {mean_w}"

    # 2. End-to-end build_training_sample + raw_request_training.validate_rollout
    rec = _proxy_record(15, sid="strat-sid")
    sample = env.build_training_sample(rec, sid="strat-sid", max_training_requests=6, mandatory_request_indices={4, 15})
    assert sample["selection_method"] == "stratified_without_replacement"
    assert sample["mandatory_request_indices"] == [4, 15]
    selected, full_toks = RRT.validate_rollout(sample)
    assert len(selected) == 6 and full_toks == sample["full_completion_tokens"]
    sel_ids = {q["request_index"] for q in selected}
    assert {4, 15}.issubset(sel_ids)

    # 3. Fail-closed checks: tampered weight or missing mandatory index rejected
    bad = json.loads(json.dumps(sample))
    bad["training_requests"][0]["loss_weight"] *= 1.1
    try:
        RRT.validate_rollout(bad)
        raise AssertionError("tampered loss_weight accepted")
    except RRT.InvalidRollout:
        pass

    bad2 = json.loads(json.dumps(sample))
    bad2["mandatory_request_indices"] = [1, 2, 3, 4, 15]   # includes unselected indices
    try:
        RRT.validate_rollout(bad2)
        raise AssertionError("omitted mandatory request accepted")
    except RRT.InvalidRollout:
        pass

    # 4. termination_critical_proxy_indices joins finish( calls + final live request via response_id
    tmp = Path(tmp_path or tempfile.mkdtemp())
    (tmp / "driver").mkdir(parents=True)
    (tmp / "driver" / "requests.jsonl").write_text(
        "\n".join(json.dumps({"index": i, "response_id": f"rid-{i}"}) for i in range(1, 6)) + "\n"
    )
    (tmp / "driver" / "responses.jsonl").write_text(
        json.dumps({"request": 3, "items": [{"type": "custom_tool_call", "name": "python", "input": "robot.finish()"}]}) + "\n"
    )
    crit = GC.termination_critical_proxy_indices(tmp, rec["requests"][:5])
    assert crit == {3, 5}


def test_config_validation(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    _write_critic(tmp / "critic", ["eef_z"])
    valid_spec = {"omega": 1.0, "gamma": 0.95, "step_mode": "boot", "mc_blend": 0.5, "decouple_solved_suffix": True}

    # train.advantage_arg_error
    base = dict(
        advantage_mode="physcritic", critic_dir=tmp / "critic", gae_lambda=0.9,
        ratio_mask_low=None, ratio_mask_high=None, score_centering=True, is_cap=None,
        advantage_shuffle=False, reward_mode="final_success_binary_v1",
        critic_cotrain=True, critic_hidden="none", full_finetune=True,
        pack_assignment="pack", critic_lr=1e-4, critic_updates=2,
        gigpo_spec=json.dumps(valid_spec),
    )
    assert T.advantage_arg_error(SimpleNamespace(**base)) is None
    for bad in (
        dict(advantage_mode="grpo", critic_dir=None, gae_lambda=0.0, critic_cotrain=False),
        dict(critic_hidden="current", pack_assignment="trajectory"),
        dict(gigpo_spec="not-json"),
        dict(gigpo_spec=json.dumps({"omega": -1.0})),
        dict(gigpo_spec=json.dumps({"omega": True})),
        dict(gigpo_spec=json.dumps({"unknown_key": 1})),
    ):
        assert T.advantage_arg_error(SimpleNamespace(**dict(base, **bad))), bad

    # fresh_run.validate_advantage_config
    cfg = dict(
        FR.DEFAULTS, score_centering=True, sampler_topk=20, advantage_mode="physcritic",
        critic_dir=str(tmp / "critic"), reward_mode="final_success_binary_v1",
        critic_cotrain=True, critic_hidden="none", full_finetune=True,
        solved_suffix_credit=False, stratified_finish_sampling=True,
        gigpo_spec=valid_spec,
    )
    FR.validate_advantage_config(dict(cfg))
    assert "gigpo_credit.py" in FR.SOURCE_FILES
    # Must reject decouple_solved_suffix=True together with solved_suffix_credit=True
    for bad in (
        dict(solved_suffix_credit=True),
        dict(stratified_finish_sampling="yes"),
        dict(advantage_mode="grpo", critic_dir=None, gae_lambda=0.0, critic_cotrain=False),
        dict(gigpo_spec={"gamma": 0.0}),
    ):
        try:
            FR.validate_advantage_config(dict(cfg, **bad))
            raise AssertionError(f"bad config accepted: {bad}")
        except FR.RunError:
            pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"GIGPO_CREDIT_TESTS OK ({len(tests)})")
