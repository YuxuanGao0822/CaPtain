import json
import subprocess
from pathlib import Path

import pytest

from scripts import step0_offline_audit as audit


def test_resolve_relocated_episode_below_submit_step(tmp_path):
    run = tmp_path / "archive" / "runs" / "goal-run"
    episode = run / "episodes-node0" / "step-12" / "libero_goal_1_seed-1017"
    episode.mkdir(parents=True)
    (episode / "hidden_request_marks.jsonl").touch()
    index = audit._build_episode_index([], [tmp_path], run.name)
    assert audit._resolve_ep_dir(f"/old-server/episodes/step-12/{episode.name}", index) == episode


def test_source_patch_restores_final_staged_unstaged_and_untracked_files(tmp_path):
    repo = tmp_path / "source"
    repo.mkdir()
    def git(*args, cwd=repo, data=None):
        subprocess.run(["git", *args], cwd=cwd, input=data, check=True, capture_output=True)

    git("init", "-q")
    tracked = repo / "tracked.py"
    tracked.write_text("x = 1\n")
    git("add", "tracked.py")
    git("-c", "user.name=Archive Test", "-c", "user.email=test@example.org",
        "-c", "commit.gpgsign=false", "commit", "-qm", "base")
    tracked.write_text("x = 2\n")
    git("add", "tracked.py")
    tracked.write_text("x = 3\n")
    added = repo / "new diagnostics.py"
    added.write_text("from math import sqrt\n")

    patch = audit._source_patch(repo)
    restored = tmp_path / "restored"
    git("worktree", "add", "--detach", "-q", str(restored), "HEAD")
    git("apply", "--binary", "-", cwd=restored, data=patch)
    assert (restored / tracked.name).read_bytes() == tracked.read_bytes()
    assert (restored / added.name).read_bytes() == added.read_bytes()


def test_finish_assignment_preserves_ambiguous_host_timestamps(tmp_path):
    marks = [{"request_index": i, "t_s": t} for i, t in [(1, 0.250), (2, 1.023), (3, 2.001)]]
    events = [
        {"source": "agent", "verdict": "reject", "t_s": 0.5},
        {"source": "agent", "verdict": "reject", "t_s": 1.0},  # rounded across the second mark
        {"source": "agent", "verdict": "accepted", "t_s": 1.7},
        {"source": "driver", "verdict": "accepted", "t_s": 2.4},
    ]
    for name, rows in (("hidden_request_marks", marks), ("finish_attempts", events)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    grouped, rejects, ambiguous = audit._finish_events(tmp_path)
    assert grouped == {1: {"reject"}, 2: {"accepted"}}
    assert rejects == 2
    assert ambiguous == 1


def test_bundle_preserves_zero_token_traces_and_resolves_node_raw_records(tmp_path):
    old = tmp_path / "old"
    root = tmp_path / "archive"
    run = root / "runs" / "wave1"
    snapshot = run / "checkpoint-0"
    snapshot.mkdir(parents=True)
    (snapshot / "training_state.pt").touch()
    (run / "metrics.jsonl").write_text('{"step":1}\n')
    cfg = {"workspace": str(old), "prompts_per_step": 4, "num_generations": 1, "stream_group_size": 4,
           "save_steps": 12, "rollout_nodes": ["a"], "raw_record_dir": str(old / "top_level_raw"),
           "nodes": {"a": {"raw_record_dir": str(old / "node_a_records")}}}
    (run / "manifest.json").write_text(json.dumps({"config": cfg}))
    records = root / "node_a_records" / "step-1"
    records.mkdir(parents=True)
    raw = records / "id0.json.gz"
    raw.touch()
    rows = []
    for i, tokens in enumerate((16, 0, 0, None)):
        episode = run / "episodes-a" / "step-1" / f"ep{i}"
        if i < 2:
            episode.mkdir(parents=True)
            (episode / "hidden_request_marks.jsonl").touch()
        rows.append({"step": 1, "start_group": 0, "suite": "libero_goal", "task_id": 0, "seed": 1000,
                     "start_id": "start", "sid": f"id{i}", "verdict": "infrastructure_error" if i == 3 else "success",
                     "full_completion_tokens": tokens, "episode_dir": str(old / episode.name)})
    (run / "rollouts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    bundle = audit._load_run_bundle("test", "wave1", [root], 1)
    assert bundle["credit_episode_counts"] == {"eligible": 1, "excluded_no_training_tokens": 2, "excluded_verdict": 1}
    eligible, zero, missing_zero, skipped = bundle["rollouts"]
    assert eligible["_credit_eligible"] and Path(eligible["_raw_sample_path"]) == raw
    assert not zero["_credit_eligible"] and Path(zero["_resolved_ep_dir"]).name == "ep1"
    assert not missing_zero["_credit_eligible"] and missing_zero["_resolved_ep_dir"] is None
    assert not skipped["_credit_eligible"]


def test_draft_pair_uses_relocated_assets_and_independent_raw_dirs(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    critic = new / "critic" / "warm_start"
    model = new / "models" / "CaPtain-4B-SFT"
    critic.mkdir(parents=True)
    model.mkdir(parents=True)
    (critic / "feature_spec.json").write_text(json.dumps({"feature_version": audit.CF.FEATURE_VERSION,
        "features": ["eef_z"], "mean": [0.0], "std": [1.0], "task_vocab": ["libero_goal:0"]}))
    (critic / "critic_mlp.pt").touch()
    (model / "config.json").write_text("{}")
    cfg = {**audit.FR.DEFAULTS, "workspace": str(old), "critic_dir": str(old / "critic/warm_start"),
           "base_model": str(old / "models/CaPtain-4B-SFT"), "continue_from": str(old / "checkpoint-24"),
           "advantage_mode": "physcritic", "critic_cotrain": True, "critic_hidden": "none", "gae_lambda": 0.9,
           "reward_mode": "final_success_binary_v1", "gigpo_spec": {"omega": 1.0}, "streaming": True,
           "stream_group_size": 4, "num_generations": 1, "prompts_per_step": 16, "grad_accum_rounds": 4,
           "lr": 2.5e-6, "warmup_attempts": 64, "curriculum_suites": ["libero_goal"], "nnodes": 1,
           "rollout_nodes": ["a"], "nodes": {"a": {"hostname": "node-a", "host": "localhost", "egl": 0,
                                                  "raw_record_dir": str(old / "b1-raw")}}}
    bundle = {"config": cfg, "manifest": {"source_hashes": {}}}
    resolved_critic = audit._resolve_critic_dir(bundle, [new])
    resolved_model = audit._resolve_base_model(cfg, [new])
    assert resolved_critic == critic and resolved_model == model
    boot, mc = audit._build_proposed_configs(bundle, new, resolved_critic, resolved_model)
    for arm in (boot, mc):
        assert arm["critic_dir"] == str(critic) and arm["base_model"] == str(model)
        assert arm["continue_from"] is None and "raw_record_dir" not in arm["nodes"]["a"]
    assert boot["raw_record_dir"] != mc["raw_record_dir"]
    assert cfg["nodes"]["a"]["raw_record_dir"] == str(old / "b1-raw")


def test_credit_trace_requires_evidence_for_empty_call_log(tmp_path):
    driver = tmp_path / "driver"
    driver.mkdir()
    reqs = driver / "requests.jsonl"
    reqs.write_text('{"index":1,"response_id":"old","replayed":true}\n'
                    '{"index":2,"response_id":"live"}\n{"index":3,"response_id":null}\n')
    result = tmp_path / "result.json"
    result.write_text('{"action_requests":0,"tool_requests":0}')
    assert audit._credit_trace_ids(tmp_path) == {2: "live"}
    result.write_text('{"action_requests":0,"tool_requests":1}')
    with pytest.raises(audit.AuditDataError, match="host recorded 1 calls"):
        audit._credit_trace_ids(tmp_path)
    (tmp_path / "calls.jsonl").write_text('{"call_index":1}\n')
    assert audit._credit_trace_ids(tmp_path) == {2: "live"}
    reqs.unlink()
    with pytest.raises(audit.AuditDataError, match="driver request log"):
        audit._credit_trace_ids(tmp_path)
