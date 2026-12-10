"""Unit tests for rl/frontier_fork.py and its fresh_run / config wiring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import fresh_run as FR
import frontier_fork as FF


def _write_mark_state(ep_dir: Path, req_idx: int, seed_val: float = 1.0) -> Path:
    d = ep_dir / "mark_states"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"req_{req_idx}.npy"
    np.save(p, np.array([seed_val, seed_val + 1.0, seed_val + 2.0], dtype=np.float64), allow_pickle=False)
    return p


def _row(
    req_idx: int,
    *,
    n_sat: int = 0,
    n_goals: int = 2,
    grip_open: float = 1.0,
    closure: list[float] | None = None,
    active_is_joint: bool = False,
    eef_tgt_dist: float = 0.25,
    ever_held: bool = False,
    n_close: int = 0,
) -> dict:
    sat = [i < n_sat for i in range(n_goals)]
    return {
        "request_index": req_idx,
        "goal_sat": sat,
        "goal_closure": closure if closure is not None else [0.0] * n_goals,
        "f": {
            "n_sat": float(n_sat),
            "n_goals": float(n_goals),
            "all_sat": float(n_sat >= n_goals),
            "grip_open": float(grip_open),
            "active_is_joint": float(active_is_joint),
            "eef_tgt_dist": float(eef_tgt_dist),
            "ever_held": float(ever_held),
            "n_close": int(n_close),
        },
    }


def _fail_result(ep_dir: Path, *, suite: str = "libero_10", task_id: int = 6, seed: int = 1010, sid: str = "s1") -> dict:
    return {
        "suite": suite,
        "task_id": task_id,
        "seed": seed,
        "sid": sid,
        "episode_dir": str(ep_dir),
        "verdict": "failure",
        "start_group": 0,
        "diagnostics": {"host_final_success": False},
    }


def test_frontier_spec_validation_and_defaults() -> None:
    assert FF.frontier_spec_error({}) is None
    resolved = FF.resolve_frontier_spec({"fork_fraction": 0.4, "min_pool_size": 2})
    assert resolved["fork_fraction"] == 0.4
    assert resolved["min_pool_size"] == 2
    assert resolved["frontier_horizon"] == 40
    assert FF.frontier_spec_error({"unknown_knob": 1}) is not None
    assert FF.frontier_spec_error({"fork_fraction": 1.5}) is not None
    assert FF.frontier_spec_error({"frontier_horizon": 2}) is not None


def test_extract_prefers_earliest_stable_subgoal_and_skips_closed_gripper(tmp_path: Path) -> None:
    ep = tmp_path / "ep_sub"
    for r in (1, 2, 3, 4):
        _write_mark_state(ep, r, float(r))
    rows = [
        _row(1, n_sat=0, n_goals=2, grip_open=1.0),
        _row(2, n_sat=1, n_goals=2, grip_open=0.1),  # unstable (gripper closed) -> skipped
        _row(3, n_sat=1, n_goals=2, grip_open=0.9),  # first stable peak -> selected
        _row(4, n_sat=1, n_goals=2, grip_open=0.9),
    ]
    spec = FF.resolve_frontier_spec({})
    cand = FF.extract_frontier_candidate(ep, rows, _fail_result(ep), spec)
    assert cand is not None
    assert cand["tier"] == "subgoal"
    assert cand["request_index"] == 3
    assert cand["n_sat"] == 1


def test_extract_multistage_chaining_requires_strictly_higher_n_sat(tmp_path: Path) -> None:
    ep = tmp_path / "ep_chain"
    for r in (1, 2, 3):
        _write_mark_state(ep, r, float(r))
    # Forked episode already starts at 1/3 and advances to 2/3 at req 3
    rows = [
        _row(1, n_sat=1, n_goals=3, grip_open=1.0),
        _row(2, n_sat=1, n_goals=3, grip_open=1.0),
        _row(3, n_sat=2, n_goals=3, grip_open=0.95),
    ]
    cand = FF.extract_frontier_candidate(ep, rows, _fail_result(ep), FF.resolve_frontier_spec({}))
    assert cand is not None
    assert cand["tier"] == "subgoal"
    assert cand["request_index"] == 3
    assert cand["n_sat"] == 2


def test_extract_progress_and_pre_grasp_fallbacks(tmp_path: Path) -> None:
    spec = FF.resolve_frontier_spec({})

    # Tier 2: joint progress on 0/1 Goal task
    ep_prog = tmp_path / "ep_prog"
    for r in (1, 2, 3):
        _write_mark_state(ep_prog, r, float(r))
    rows_prog = [
        _row(1, n_sat=0, n_goals=1, closure=[0.0], active_is_joint=True),
        _row(2, n_sat=0, n_goals=1, closure=[0.35], active_is_joint=True, grip_open=0.8),
        _row(3, n_sat=0, n_goals=1, closure=[0.20], active_is_joint=True, grip_open=0.8),
    ]
    c_prog = FF.extract_frontier_candidate(ep_prog, rows_prog, _fail_result(ep_prog, suite="libero_goal", task_id=0), spec)
    assert c_prog is not None and c_prog["tier"] == "progress" and c_prog["request_index"] == 2

    # Tier 3: pre_grasp when closure is small but rollout attempted grasp
    ep_pg = tmp_path / "ep_pg"
    for r in (1, 2, 3):
        _write_mark_state(ep_pg, r, float(r))
    rows_pg = [
        _row(1, n_sat=0, n_goals=1, eef_tgt_dist=0.30, grip_open=1.0),
        _row(2, n_sat=0, n_goals=1, eef_tgt_dist=0.06, grip_open=0.95),
        _row(3, n_sat=0, n_goals=1, eef_tgt_dist=0.05, grip_open=0.10, ever_held=True, n_close=1),
    ]
    c_pg = FF.extract_frontier_candidate(ep_pg, rows_pg, _fail_result(ep_pg, suite="libero_goal", task_id=3), spec)
    assert c_pg is not None and c_pg["tier"] == "pre_grasp" and c_pg["request_index"] == 2


class _DummyCurriculum:
    def __init__(self) -> None:
        self.budget = 60
        self.fresh_horizon = 60
        self.reward_mode = "final_success_binary_v1"
        self.train_all_on_success = True
        self._cycle = [
            ("libero_spatial", 0, 1001),
            ("libero_10", 6, 1002),
            ("libero_object", 1, 1003),
            ("libero_goal", 3, 1004),
        ]
        self._i = 0

    def next_batch(self, n: int) -> list[dict]:
        out = []
        for _ in range(n):
            suite, tid, seed = self._cycle[self._i % len(self._cycle)]
            self._i += 1
            out.append({
                "start_id": f"fresh:{suite}:{tid}:{seed}",
                "trajectory_id": f"traj:{suite}:{tid}:{seed}",
                "suite": suite,
                "task_id": tid,
                "seed": seed,
                "K": 0,
                "horizon": 60,
            })
        return out


def test_frontier_pool_lifecycle_ema_retirement_eviction_and_resume(tmp_path: Path) -> None:
    spec = {
        "fork_fraction": 0.5,
        "min_pool_size": 2,
        "retire_min_trials": 4,
        "retire_success_rate": 0.75,
        "evict_zero_trials": 4,
        "frontier_horizon": 36,
    }
    pool = FF.FrontierPool(tmp_path / "frontier_states", spec, seed=17)
    curr = _DummyCurriculum()

    # Before min_pool_size, all draws are fresh K=0
    batch0 = pool.draw_starts(4, curr)
    assert len(batch0) == 4 and all("frontier_fork_id" not in e for e in batch0)

    # Feed 2 failed Long episodes that reached 1/2 -> populates 2 subgoal forks
    entries, results, rows_by_dir = [], [], {}
    for idx in (1, 2):
        ep = tmp_path / f"src_{idx}"
        _write_mark_state(ep, 2, float(idx))
        rows_by_dir[str(ep)] = [
            _row(1, n_sat=0, n_goals=2, grip_open=1.0),
            _row(2, n_sat=1, n_goals=2, grip_open=0.95),
        ]
        e = {"suite": "libero_10", "task_id": 6, "seed": 1000 + idx, "K": 0}
        r = _fail_result(ep, suite="libero_10", task_id=6, seed=1000 + idx, sid=f"src_{idx}")
        entries.append(e)
        results.append(r)
    stats1 = pool.observe_batch(entries, results, step=1, rows_by_dir=rows_by_dir)
    assert stats1["frontier/pool_size"] == 2
    assert stats1["frontier/added_subgoal"] == 2
    ema_before = pool.task_ema["libero_10:6"]
    assert ema_before < 0.5  # fresh failures lowered task EMA

    # Now draw 4 starts: 2 fresh + 2 frontier forks
    batch1 = pool.draw_starts(4, curr)
    forks = [e for e in batch1 if "frontier_fork_id" in e]
    fresh = [e for e in batch1 if "frontier_fork_id" not in e]
    assert len(forks) == 2 and len(fresh) == 2
    for f in forks:
        assert f["K"] == 0 and f["horizon"] == 36
        assert Path(f["post_calibration_state_file"]).is_file()
        assert len(f["post_calibration_state_sha256"]) == 64

    # Fork 0 gets 3/4 success -> retired as mastered; Fork 1 gets 0/4 -> evicted as dead.
    # Task EMA must NOT change from fork outcomes!
    f0, f1 = forks[0], forks[1]
    eval_entries = [f0] * 4 + [f1] * 4
    eval_results = [
        {"suite": "libero_10", "task_id": 6, "seed": f0["seed"], "sid": f"r0_{i}", "verdict": "success" if i < 3 else "failure",
         "frontier_fork_id": f0["frontier_fork_id"], "diagnostics": {"host_final_success": i < 3}}
        for i in range(4)
    ] + [
        {"suite": "libero_10", "task_id": 6, "seed": f1["seed"], "sid": f"r1_{i}", "verdict": "failure",
         "frontier_fork_id": f1["frontier_fork_id"], "diagnostics": {"host_final_success": False}}
        for i in range(4)
    ]
    stats2 = pool.observe_batch(eval_entries, eval_results, step=2, rows_by_dir={})
    assert stats2["frontier/retired_mastered"] == 1
    assert stats2["frontier/evicted_dead"] == 1
    assert stats2["frontier/pool_size"] == 0
    assert pool.task_ema["libero_10:6"] == pytest.approx(ema_before)

    # Checkpoint state_dict / load_state_dict round-trip
    ep3 = tmp_path / "src_3"
    _write_mark_state(ep3, 2, 9.0)
    pool.observe_batch(
        [{"suite": "libero_goal", "task_id": 5, "seed": 1009, "K": 0}],
        [_fail_result(ep3, suite="libero_goal", task_id=5, seed=1009, sid="src_3")],
        step=3,
        rows_by_dir={str(ep3): [_row(1, n_sat=0, n_goals=1, closure=[0.0]), _row(2, n_sat=0, n_goals=1, closure=[0.40])]},
    )
    saved = pool.state_dict()
    restored = FF.FrontierPool(tmp_path / "frontier_states", spec, seed=17)
    restored.load_state_dict(saved)
    assert restored.forks.keys() == pool.forks.keys()
    assert restored.task_ema == pool.task_ema


def test_observe_batch_handles_non_streaming_group_expansion(tmp_path: Path) -> None:
    pool = FF.FrontierPool(tmp_path / "frontier_states", {"min_pool_size": 1}, seed=7)
    entry = {"suite": "libero_10", "task_id": 1, "seed": 1001, "K": 0}
    rows_by_dir = {}
    results = []
    for k in range(4):
        ep = tmp_path / f"ns_{k}"
        _write_mark_state(ep, 2, float(k + 1))
        rows_by_dir[str(ep)] = [
            _row(1, n_sat=0, n_goals=2, grip_open=1.0),
            _row(2, n_sat=1, n_goals=2, grip_open=0.95),
        ]
        r = _fail_result(ep, suite="libero_10", task_id=1, seed=1001, sid=f"ns_{k}")
        r.pop("start_group", None)
        r["group"] = 0
        results.append(r)
    stats = pool.observe_batch([entry], results, step=1, rows_by_dir=rows_by_dir)
    assert stats["frontier/batch_fresh_n"] == 4
    assert stats["frontier/added_subgoal"] == 4
    assert all(item["all_fail_parent"] is True for item in pool.forks.values())


def test_fresh_run_wires_frontier_fork_to_env_and_train_commands(tmp_path: Path) -> None:
    import copy

    assert "frontier_fork.py" in FR.SOURCE_FILES
    assert "frontier_fork" in FR.LAYOUT_KEYS
    assert FR.DEFAULTS["frontier_fork"] is None

    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"schema_version": "segment-bank/v1", "sha256": "0" * 64, "trajectories": {}, "starts": {}}))
    critic = tmp_path / "critic"
    critic.mkdir()
    (critic / "feature_spec.json").write_text(json.dumps({
        "feature_version": "physics-critic-features/v1",
        "features": ["eef_x"],
        "mean": [0.0],
        "std": [1.0],
        "task_vocab": ["libero_goal:0"],
    }))
    (critic / "critic_mlp.pt").write_bytes(b"dummy")

    nodes = copy.deepcopy(FR.DEFAULTS["nodes"])
    nodes["a"].update(hostname="h", host="127.0.0.1")
    overrides = {
        "nnodes": 1,
        "train_gpus": [0],
        "nodes": nodes,
        "run_dir": str(tmp_path / "run"),
        "repo": str(tmp_path / "repo"),
        "harness": str(tmp_path / "harness"),
        "base_model": str(tmp_path / "sft"),
        "runtime_tool_contract": "python-runtime/v1",
        "segment_bank": str(bank),
        "prompts_per_step": 16,
        "num_generations": 1,
        "streaming": True,
        "stream_group_size": 4,
        "group_advantage": "group",
        "score_centering": True,
        "sampler_topk": 20,
        "full_finetune": True,
        "advantage_mode": "physcritic",
        "reward_mode": "final_success_binary_v1",
        "critic_dir": str(critic),
        "critic_cotrain": True,
        "critic_hidden": "none",
        "frontier_fork": {"fork_fraction": 0.5, "min_pool_size": 4},
    }
    norm = FR.normalize_config(overrides)
    assert norm["frontier_fork"]["fork_fraction"] == 0.5
    cmds = FR.role_commands(norm, "a")
    assert "--save-mark-states" in cmds["env"]
    assert "--frontier-fork" in cmds["train"]


def test_env_server_run_episode_forwards_frontier_server_args_safely(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import env_server as env

    cfg = {
        "harness": tmp_path,
        "root": tmp_path / "rollouts",
        "proxy": "http://proxy",
        "model_name": "policy",
        "sam3_url": "http://perception",
        "molmo_url": "http://grounding",
        "max_concurrency": 4,
        "max_training_requests": 4,
        "save_mark_states": True,
        "episode": {
            "profile": "captain",
            "context_window": 65536,
            "max_output_tokens": 4096,
            "max_images": 12,
            "max_requests": 40,
            "wall_time": 720,
            "grace_s": 60,
            "max_actions": 150,
            "max_tool_calls": 600,
            "runtime_tool_contract": "python-runtime/v1",
        },
    }
    monkeypatch.setattr(env, "STATE", cfg)
    captured: dict = {}

    class _Stop(Exception):
        pass

    def fake_popen(command, **kw):
        captured["command"] = command
        raise _Stop

    monkeypatch.setattr(env, "_launch_gate", lambda: 0)
    monkeypatch.setattr(env.subprocess, "Popen", fake_popen)

    pcs = tmp_path / "frontier_states" / "f0001_00001_sub.npy"
    pcs.parent.mkdir(parents=True)
    pcs.write_bytes(b"state")
    entry = {
        "K": 0,
        "horizon": 40,
        "post_calibration_state_file": str(pcs),
        "post_calibration_state_sha256": "a" * 64,
        "frontier_fork_id": "f0001_00001_sub",
        "frontier_tier": "subgoal",
    }
    with pytest.raises(_Stop):
        env.run_episode({"suite": "libero_10", "task_id": 6, "seed": 1001, "sid": "s1", "step": 1}, segment=entry)

    cmd = captured["command"]
    assert "--server-arg=--save-mark-states" in cmd
    assert "--server-arg=--post-calibration-state-file" in cmd
    assert f"--server-arg={pcs}" in cmd
    assert "--server-arg=--post-calibration-state-sha256" in cmd
    assert f"--server-arg={'a' * 64}" in cmd
    assert str(pcs.parent) in [cmd[i + 1] for i, a in enumerate(cmd) if a == "--sandbox-hide"]

    # Verify Python argparse parses all forwarded --server-arg=... tokens without error.
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-arg", action="append", default=[])
    server_arg_tokens = [tok for tok in cmd if tok.startswith("--server-arg=")]
    parsed = ap.parse_args(server_arg_tokens)
    assert parsed.server_arg == [
        "--save-mark-states",
        "--post-calibration-state-file",
        str(pcs),
        "--post-calibration-state-sha256",
        "a" * 64,
    ]


def test_fork_of_fork_blocks_progress_and_pre_grasp_but_allows_subgoal_chaining(tmp_path: Path) -> None:
    pool = FF.FrontierPool(tmp_path / "frontier_states", {"min_pool_size": 1}, seed=11)

    # 1. Failed fork rollout with pre_grasp / progress must NOT self-clone into pool
    ep_pg = tmp_path / "fork_pg"
    _write_mark_state(ep_pg, 2, 1.0)
    rows_pg = [
        _row(1, n_sat=0, n_goals=1, eef_tgt_dist=0.09, grip_open=1.0),
        _row(2, n_sat=0, n_goals=1, eef_tgt_dist=0.06, grip_open=0.95, ever_held=True, n_close=1),
    ]
    res_pg = _fail_result(ep_pg, suite="libero_goal", task_id=3, seed=1001, sid="fork_pg_s1")
    res_pg["frontier_fork_id"] = "f0001_00001_pre"

    ep_pr = tmp_path / "fork_pr"
    _write_mark_state(ep_pr, 2, 2.0)
    rows_pr = [
        _row(1, n_sat=0, n_goals=1, closure=[0.0], active_is_joint=True),
        _row(2, n_sat=0, n_goals=1, closure=[0.40], active_is_joint=True, grip_open=0.9),
    ]
    res_pr = _fail_result(ep_pr, suite="libero_goal", task_id=0, seed=1002, sid="fork_pr_s1")
    res_pr["frontier_fork_id"] = "f0001_00002_pro"

    # 2. Failed fork rollout that strictly advances subgoal (1/3 -> 2/3) MUST still chain
    ep_sub = tmp_path / "fork_sub"
    _write_mark_state(ep_sub, 2, 3.0)
    rows_sub = [
        _row(1, n_sat=1, n_goals=3, grip_open=1.0),
        _row(2, n_sat=2, n_goals=3, grip_open=0.95),
    ]
    res_sub = _fail_result(ep_sub, suite="libero_10", task_id=6, seed=1003, sid="fork_sub_s1")
    res_sub["frontier_fork_id"] = "f0001_00003_sub"

    entries = [
        {"suite": "libero_goal", "task_id": 3, "seed": 1001, "K": 0, "frontier_fork_id": "f0001_00001_pre"},
        {"suite": "libero_goal", "task_id": 0, "seed": 1002, "K": 0, "frontier_fork_id": "f0001_00002_pro"},
        {"suite": "libero_10", "task_id": 6, "seed": 1003, "K": 0, "frontier_fork_id": "f0001_00003_sub"},
    ]
    stats = pool.observe_batch(
        entries,
        [res_pg, res_pr, res_sub],
        step=2,
        rows_by_dir={str(ep_pg): rows_pg, str(ep_pr): rows_pr, str(ep_sub): rows_sub},
    )
    assert stats["frontier/added_pre_grasp"] == 0
    assert stats["frontier/added_progress"] == 0
    assert stats["frontier/added_subgoal"] == 1
    assert stats["frontier/pool_size"] == 1


def test_load_state_dict_purges_disabled_tiers_and_dead_forks_on_resume(tmp_path: Path) -> None:
    pool_v1 = FF.FrontierPool(tmp_path / "frontier_states", {"min_pool_size": 1, "evict_zero_trials": 8}, seed=17)

    ep_sub_ok = tmp_path / "ep_sub_ok"
    ep_sub_dead = tmp_path / "ep_sub_dead"
    ep_pro = tmp_path / "ep_pro"
    ep_pre = tmp_path / "ep_pre"
    for idx, ep in enumerate((ep_sub_ok, ep_sub_dead, ep_pro, ep_pre), start=1):
        _write_mark_state(ep, 2, float(idx))

    rows_by_dir = {
        str(ep_sub_ok): [_row(1, n_sat=0, n_goals=2), _row(2, n_sat=1, n_goals=2, grip_open=0.9)],
        str(ep_sub_dead): [_row(1, n_sat=0, n_goals=2), _row(2, n_sat=1, n_goals=2, grip_open=0.9)],
        str(ep_pro): [_row(1, n_sat=0, n_goals=1, closure=[0.0]), _row(2, n_sat=0, n_goals=1, closure=[0.45], grip_open=0.9)],
        str(ep_pre): [_row(1, n_sat=0, n_goals=1, eef_tgt_dist=0.3), _row(2, n_sat=0, n_goals=1, eef_tgt_dist=0.06, grip_open=0.9, n_close=1)],
    }
    entries = [
        {"suite": "libero_10", "task_id": 1, "seed": 1001, "K": 0},
        {"suite": "libero_10", "task_id": 2, "seed": 1002, "K": 0},
        {"suite": "libero_goal", "task_id": 0, "seed": 1003, "K": 0},
        {"suite": "libero_goal", "task_id": 3, "seed": 1004, "K": 0},
    ]
    results = [
        _fail_result(ep_sub_ok, suite="libero_10", task_id=1, seed=1001, sid="s1"),
        _fail_result(ep_sub_dead, suite="libero_10", task_id=2, seed=1002, sid="s2"),
        _fail_result(ep_pro, suite="libero_goal", task_id=0, seed=1003, sid="s3"),
        _fail_result(ep_pre, suite="libero_goal", task_id=3, seed=1004, sid="s4"),
    ]
    pool_v1.observe_batch(entries, results, step=1, rows_by_dir=rows_by_dir)
    assert len(pool_v1.forks) == 4
    # Simulate 0/4 failures on ep_sub_dead (not evicted yet under evict_zero_trials=8)
    for item in pool_v1.forks.values():
        if item["parent_sid"] == "s2":
            item["trials"] = 4
            item["successes"] = 0

    saved = pool_v1.state_dict()
    pool_v2 = FF.FrontierPool(
        tmp_path / "frontier_states",
        {
            "fork_fraction": 0.25,
            "allow_progress": False,
            "allow_pre_grasp": False,
            "evict_zero_trials": 4,
            "min_pool_size": 4,
        },
        seed=17,
    )
    pool_v2.load_state_dict(saved)
    assert len(pool_v2.forks) == 1
    only = next(iter(pool_v2.forks.values()))
    assert only["tier"] == "subgoal" and only["parent_sid"] == "s1"
