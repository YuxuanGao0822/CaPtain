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


def test_anchor_include_perc_called_switch_and_causality(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp()) / "ep_causality"
    tmp.mkdir(parents=True)
    # Req 1 calls segment (perception), Req 2 & 3 call move_to.
    # Marks store call_index completed BEFORE each request: 0 before req 1, 1 before req 2, 2 before req 3.
    goal = {
        "satisfied": False,
        "target_position_m": [0.5, 0.0, 0.02],
        "destination_position_m": [0.6, 0.1, 0.02],
        "distance_to_goal": 0.14,
        "progress_kind": "object",
    }
    marks = [
        {"request_index": 1, "call_index": 0, "eef": [0.5, 0.0, 0.25], "goal_states": {"g0": goal},
         "objects": {"bowl": [0.5, 0.0, 0.02]}, "environment_step": 10},
        {"request_index": 2, "call_index": 1, "eef": [0.5, 0.0, 0.25], "goal_states": {"g0": goal},
         "objects": {"bowl": [0.5, 0.0, 0.02]}, "environment_step": 10},
        {"request_index": 3, "call_index": 2, "eef": [0.5, 0.0, 0.20], "goal_states": {"g0": goal},
         "objects": {"bowl": [0.5, 0.0, 0.02]}, "environment_step": 20},
    ]
    calls = [
        {"call_index": 1, "name": "segment", "arguments": {}, "success": True, "consumes_action": False},
        {"call_index": 2, "name": "move_to", "arguments": {"gripper": "open"}, "success": True, "consumes_action": True},
        {"call_index": 3, "name": "move_to", "arguments": {"gripper": "open"}, "success": True, "consumes_action": True},
    ]
    reqs = [{"index": i, "response_id": f"c-r{i}"} for i in (1, 2, 3)]
    (tmp / "hidden_request_marks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in marks))
    (tmp / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in calls))
    (tmp / "driver").mkdir()
    (tmp / "driver" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))

    rows, _ = PC.cf.episode_states(str(tmp))
    # Request 1 issued a perception call (req_perc == 1), yet pre-request perc_called MUST be 0.0 (no current-action leak)
    assert rows[0]["req_perc"] == 1
    assert rows[0]["f"]["perc_called"] == 0.0 and rows[0]["f"]["n_perc"] == 0
    # Request 2 sees historical perception from request 1
    assert rows[1]["req_perc"] == 0
    assert rows[1]["f"]["perc_called"] == 1.0 and rows[1]["f"]["n_perc"] == 1

    k_true_0 = GC.anchor_state_key(rows[0], scope_key=("group", 0), include_perc_called=True)
    k_true_1 = GC.anchor_state_key(rows[1], scope_key=("group", 0), include_perc_called=True)
    assert len(k_true_0) == 6 and k_true_0 != k_true_1

    k_false_0 = GC.anchor_state_key(rows[0], scope_key=("group", 0), include_perc_called=False)
    k_false_1 = GC.anchor_state_key(rows[1], scope_key=("group", 0), include_perc_called=False)
    assert len(k_false_0) == 5 and k_false_0 == k_false_1


def test_four_way_anchor_aggregation_invariants():
    # Helper to run one spec and return (ep_records_copy, buf, by_(ep,req)_audit_map)
    def run_spec(ep_recs_in, gkeys, spec):
        ep_copy = {
            i: {
                **rec,
                "rows": [dict(r, f=dict(r["f"])) for r in rec["rows"]],
                "adv_gae": dict(rec["adv_gae"]),
                "imm": dict(rec["imm"]) if rec.get("imm") is not None else None,
                "rids": dict(rec["rids"]),
            }
            for i, rec in ep_recs_in.items()
        }
        total_reqs = sum(len(r["rows"]) for r in ep_copy.values())
        keyed = [None] * len(ep_copy)
        buf = {"adv": [0.0] * total_reqs}
        audit = []
        GC.apply_gigpo_advantages(keyed, buf, ep_copy, gkeys, sigma=1.0, spec=spec, audit_out=audit)
        amap = {(a["ep_idx"], a["request_index"]): a for a in audit}
        return ep_copy, buf, amap

    # Build 4-rollout group (G=4):
    # - Anchor A ("pre_approach", norm_dist=0.9): visited by all 4 rollouts (M=4); ep 0 visits 3 times with strictly ordered utilities
    # - Anchor B ("pre_grasp", norm_dist=0.5): visited by ep 0, 1, 2 (M=3)
    # - Anchor C ("held_lifted", norm_dist=0.4, grip_closed=1.0): visited by ep 0, 1 (M=2)
    # - Anchor D ("transport", norm_dist=0.3, grip_closed=1.0): visited ONLY by ep 0 twice (M=1, N=2) + ep 3 single unique anchor E (M=1, N=1)
    def build_group(u0_shift: float = 0.0, ep1_repeats: int = 1):
        rows0 = [
            _row(1, "pre_approach", norm_dist=0.9),
            _row(2, "pre_approach", norm_dist=0.9),
            _row(3, "pre_approach", norm_dist=0.9),
            _row(4, "pre_grasp", norm_dist=0.5),
            _row(5, "held_lifted", norm_dist=0.4, grip_closed=1.0),
            _row(6, "transport", norm_dist=0.3, grip_closed=1.0),
            _row(7, "transport", norm_dist=0.3, grip_closed=1.0),
        ]
        adv0 = {
            1: 0.10 + u0_shift,
            2: 0.25 + u0_shift,
            3: 0.45 + u0_shift,
            4: 0.30,
            5: 0.50,
            6: 0.20,
            7: 0.35,
        }
        rows1 = [_row(k, "pre_approach", norm_dist=0.9) for k in range(1, ep1_repeats + 1)] + [
            _row(ep1_repeats + 1, "pre_grasp", norm_dist=0.5),
            _row(ep1_repeats + 2, "held_lifted", norm_dist=0.4, grip_closed=1.0),
        ]
        adv1 = {k: -0.20 for k in range(1, ep1_repeats + 1)}
        adv1[ep1_repeats + 1] = -0.10
        adv1[ep1_repeats + 2] = -0.15

        rows2 = [
            _row(1, "pre_approach", norm_dist=0.9),
            _row(2, "pre_grasp", norm_dist=0.5),
        ]
        adv2 = {1: 0.05, 2: 0.10}

        rows3 = [
            _row(1, "pre_approach", norm_dist=0.9),
            _row(2, "near_goal", norm_dist=0.1, grip_closed=1.0),  # M=1, N=1 singleton
        ]
        adv3 = {1: -0.30, 2: 0.42}

        recs = {}
        offset = 0
        for idx, (rws, adv, ret, ok) in enumerate((
            (rows0, adv0, 1.0, True),
            (rows1, adv1, -0.1, False),
            (rows2, adv2, -0.1, False),
            (rows3, adv3, -0.1, False),
        )):
            recs[idx] = {
                "rows": rws, "task_key": "libero_goal:2", "adv_gae": adv,
                "imm": None, "ret": ret, "total_return": ret,
                "host_success": ok, "agent_finished": ok,
                "rids": {int(r["request_index"]): f"e{idx}-r{int(r['request_index'])}" for r in rws},
                "buf_start": offset,
            }
            offset += len(rws)
        return recs

    base_recs = build_group(u0_shift=0.0, ep1_repeats=1)
    # Pure GAE step utility (mc_blend=0 -> step_mode="gae") isolates exact control of U_{i,t} = adv_gae[req_idx]
    common = {"omega": 1.0, "gamma": 0.95, "step_mode": "gae", "scope": "group",
              "singleton": "critic", "decouple_solved_suffix": True}

    # 0. Default spec is bit-identical to explicit request_equal + anchor_include_perc_called=True
    c_def, b_def, _ = run_spec(base_recs, [0, 0, 0, 0], common)
    c_req, b_req, a_req = run_spec(base_recs, [0, 0, 0, 0],
                                   {**common, "agg_mode": "request_equal", "anchor_include_perc_called": True})
    assert b_def["adv"] == b_req["adv"]
    for i in range(4):
        assert c_def[i]["adv_combined"] == c_req[i]["adv_combined"]

    _, _, a_rol = run_spec(base_recs, [0, 0, 0, 0], {**common, "agg_mode": "rollout_equal"})
    _, _, a_raw = run_spec(base_recs, [0, 0, 0, 0], {**common, "agg_mode": "raw_loro"})
    _, _, a_shr = run_spec(base_recs, [0, 0, 0, 0], {**common, "agg_mode": "shrunk_loro"})

    # 1. Zero self-inclusion in LORO baseline + shared baseline across multi-visits of rollout 0 + intra-rollout ordering
    b0_1 = a_raw[(0, 1)]["anchor_baseline"]
    b0_2 = a_raw[(0, 2)]["anchor_baseline"]
    b0_3 = a_raw[(0, 3)]["anchor_baseline"]
    expected_b0 = (-0.20 + 0.05 + (-0.30)) / 3.0
    assert math.isclose(b0_1, expected_b0, abs_tol=1e-12)
    assert b0_1 == b0_2 == b0_3
    assert a_shr[(0, 1)]["anchor_baseline"] == a_shr[(0, 2)]["anchor_baseline"] == a_shr[(0, 3)]["anchor_baseline"] == b0_1

    # Intra-rollout utility ordering (req 1 < req 2 < req 3) preserved across ALL 4 modes
    for amap in (a_req, a_rol, a_raw, a_shr):
        assert amap[(0, 1)]["a_step"] < amap[(0, 2)]["a_step"] < amap[(0, 3)]["a_step"]

    # Shifting ep 0's utilities by +10.0 MUST NOT change ep 0's LORO baseline at all
    shifted_recs = build_group(u0_shift=10.0, ep1_repeats=1)
    _, _, a_raw_shift = run_spec(shifted_recs, [0, 0, 0, 0], {**common, "agg_mode": "raw_loro"})
    _, _, a_shr_shift = run_spec(shifted_recs, [0, 0, 0, 0], {**common, "agg_mode": "shrunk_loro"})
    assert math.isclose(a_raw_shift[(0, 1)]["anchor_baseline"], b0_1, abs_tol=1e-12)
    assert math.isclose(a_shr_shift[(0, 1)]["anchor_baseline"], b0_1, abs_tol=1e-12)
    assert math.isclose(a_raw_shift[(0, 1)]["a_step"] - a_raw[(0, 1)]["a_step"], 10.0, abs_tol=1e-12)
    assert math.isclose(a_shr_shift[(0, 1)]["a_step"] - a_shr[(0, 1)]["a_step"], 10.0 * (3.0 / 4.0), abs_tol=1e-12)

    # 2. Peer repeat-count invariance: repeating ep 1's pre_approach request 6 times changes request_equal,
    #    but leaves rollout_equal, raw_loro, and shrunk_loro baselines & ep 0 step advantages bit-identical!
    rep_recs = build_group(u0_shift=0.0, ep1_repeats=6)
    _, _, a_req_rep = run_spec(rep_recs, [0, 0, 0, 0], {**common, "agg_mode": "request_equal"})
    _, _, a_rol_rep = run_spec(rep_recs, [0, 0, 0, 0], {**common, "agg_mode": "rollout_equal"})
    _, _, a_raw_rep = run_spec(rep_recs, [0, 0, 0, 0], {**common, "agg_mode": "raw_loro"})
    _, _, a_shr_rep = run_spec(rep_recs, [0, 0, 0, 0], {**common, "agg_mode": "shrunk_loro"})
    assert not math.isclose(a_req_rep[(0, 1)]["anchor_baseline"], a_req[(0, 1)]["anchor_baseline"], abs_tol=1e-6)
    for mode_base, mode_rep in ((a_rol, a_rol_rep), (a_raw, a_raw_rep), (a_shr, a_shr_rep)):
        for req_k in (1, 2, 3):
            assert math.isclose(mode_rep[(0, req_k)]["anchor_baseline"], mode_base[(0, req_k)]["anchor_baseline"], abs_tol=1e-12)
            assert math.isclose(mode_rep[(0, req_k)]["a_step"], mode_base[(0, req_k)]["a_step"], abs_tol=1e-12)

    # 3. Exact (M-1)/M shrinkage ratio across M=4 (req 1..3), M=3 (req 4), M=2 (req 5)
    assert a_raw[(0, 1)]["anchor_M"] == 4
    assert a_raw[(0, 4)]["anchor_M"] == 3
    assert a_raw[(0, 5)]["anchor_M"] == 2
    for key, r_row in a_raw.items():
        m_val = r_row["anchor_M"]
        s_row = a_shr[key]
        if m_val >= 2:
            expected_ratio = (m_val - 1.0) / m_val
            assert math.isclose(s_row["a_step"], expected_ratio * r_row["a_step"], abs_tol=1e-12)

    # 4. Strict M=1 degeneration to 0.0 in raw_loro & shrunk_loro (both N=2 intra-rollout repeat and N=1 singleton),
    #    even when singleton="critic" and adv_gae != 0 (no fabricated cross-rollout advantage or critic fallback!)
    for m1_key in ((0, 6), (0, 7), (3, 2)):
        assert a_raw[m1_key]["anchor_M"] == 1
        assert a_raw[m1_key]["anchor_baseline"] is None
        assert a_shr[m1_key]["anchor_baseline"] is None
        assert a_raw[m1_key]["a_step"] == 0.0 and a_shr[m1_key]["a_step"] == 0.0
        assert math.isclose(a_raw[m1_key]["a_final"], a_raw[m1_key]["a_macro"], abs_tol=1e-12)
        assert math.isclose(a_shr[m1_key]["a_final"], a_shr[m1_key]["a_macro"], abs_tol=1e-12)

    # A focal utility many orders larger than its peers must not cancel
    # their values when computing its external baseline.
    _, _, large = run_spec(build_group(u0_shift=1e18), [0, 0, 0, 0],
                           {**common, "agg_mode": "raw_loro"})
    assert large[(0, 1)]["anchor_baseline"] == b0_1


def test_config_validation(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    _write_critic(tmp / "critic", ["eef_z"])
    valid_spec = {
        "omega": 1.0, "gamma": 0.95, "step_mode": "boot", "mc_blend": 0.5,
        "decouple_solved_suffix": True, "anchor_include_perc_called": False, "agg_mode": "shrunk_loro",
    }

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
    for mode in GC.GIGPO_AGG_MODES:
        assert T.advantage_arg_error(SimpleNamespace(**dict(base, gigpo_spec=json.dumps({**valid_spec, "agg_mode": mode})))) is None
    for bad in (
        dict(advantage_mode="grpo", critic_dir=None, gae_lambda=0.0, critic_cotrain=False),
        dict(critic_hidden="current", pack_assignment="trajectory"),
        dict(gigpo_spec="not-json"),
        dict(gigpo_spec=json.dumps({"omega": -1.0})),
        dict(gigpo_spec=json.dumps({"omega": True})),
        dict(gigpo_spec=json.dumps({"unknown_key": 1})),
        dict(gigpo_spec=json.dumps({"anchor_include_perc_called": 1})),
        dict(gigpo_spec=json.dumps({"anchor_include_perc_called": "false"})),
        dict(gigpo_spec=json.dumps({"agg_mode": "loro"})),
        dict(gigpo_spec=json.dumps({"agg_mode": None})),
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
        dict(gigpo_spec={"anchor_include_perc_called": "yes"}),
        dict(gigpo_spec={"agg_mode": "invalid_mode"}),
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
