import json
from shutil import copytree

import pytest

from scripts import phase1_paired_eval as paired


def write_arm(root, successes):
    for i, job in enumerate(paired.official_jobs()):
        path = paired.episode_dir(root, job)
        path.mkdir(parents=True)
        success = i in successes
        data = {
            "model": "served-alias", "suite": "libero_goal", "task_id": int(job["task_id"]), "seed": int(job["seed"]),
            "init_state_index": int(job["seed"]), "termination_reason": "agent_finished" if success else "request_cap_exhausted",
            "host_final_success": success, "agent_finished": success, "wall_time_s": 41, "action_requests": 15,
            "gate_rejections": 1, "driver": {"requests": 6 if success else 60, "usage": {"total_tokens": 21, "output_tokens": 4},
                                             "chat": {"temperature": 1.0, "top_p": 1.0, "enable_thinking": "on"}},
        }
        (path / "episode_result.json").write_text(json.dumps(data))
        (path / "result.json").write_text(json.dumps({"completion_gate": True, "wall_time_expired": False}))
        (path / "server.json").write_text(json.dumps({"budgets": {"max_physical_actions": 150, "max_tool_calls": 600,
                                                                 "wall_time_s": 1080.0}}))


def test_official_seed_order_and_exact_paired_counts(tmp_path):
    c, b = tmp_path / "candidate", tmp_path / "baseline"
    write_arm(c, range(7))
    write_arm(b, [7])
    # A quarantined previous attempt has no influence on the paired analysis.
    retry = paired.episode_dir(c, paired.official_jobs()[0])
    copytree(retry, retry.with_name(retry.name + ".infra-123"))
    report = paired.comparison(c, b, "greater", "C1-24", "B2-24")
    total = report["all"]["strict"]
    assert (total["wins"], total["losses"], total["ties"], total["net_wins"]) == (7, 1, 52, 6)
    assert total["one_sided_p"] == 9 / 256
    assert total["two_sided_p"] == 18 / 256
    assert report["all"]["candidate_metrics"]["mean"]["tokens"] == 21
    assert report["all"]["candidate_metrics"]["gate_rejections_total"] == 60
    assert len(report["by_task"]) == 10 and report["by_task"]["0"]["host"]["n"] == 6
    assert [(r["task_id"], r["seed"]) for r in report["pairs"]][:11] == [(t, 11) for t in range(10)] + [(0, 12)]
    assert report["candidate"]["name"] == "C1-24"
    for arm in ("candidate", "baseline"):
        coverage = report[arm]["episodes_recording_protocol_field"]
        assert [coverage[k] for k in ("chat", "budgets", "completion_gate")] == [60, 60, 60]


def test_zero_discordance_and_direction():
    c = [{"host": True}] * 6
    b = [{"host": False}] * 6
    assert paired.paired_counts(c, c, "host", None)["one_sided_p"] is None
    assert paired.paired_counts(c, c, "host", "greater")["two_sided_p"] == 1
    assert paired.paired_counts(b, c, "host", "less")["one_sided_p"] == 1 / 64


def test_incomplete_duplicate_and_contaminated_inputs(tmp_path):
    jobs = paired.official_jobs()
    write_arm(tmp_path, [])
    first = paired.episode_dir(tmp_path, jobs[0])
    path = first / "episode_result.json"
    duplicate = tmp_path / "gpu1" / first.name / "episode_result.json"
    copytree(first, duplicate.parent)
    with pytest.raises(ValueError, match="Duplicate"):
        paired.read_arm(tmp_path, jobs)
    duplicate.unlink()
    data = json.loads(path.read_text())
    for reason in ("infrastructure_error", "wall_time_exhausted"):
        path.write_text(json.dumps({**data, "termination_reason": reason}))
        with pytest.raises(ValueError, match="contaminated"):
            paired.read_arm(tmp_path, jobs)
    path.unlink()
    with pytest.raises(ValueError, match="missing 1 official"):
        paired.read_arm(tmp_path, jobs)


def test_protocol_and_host_vs_strict(tmp_path):
    c, b = tmp_path / "candidate", tmp_path / "baseline"
    write_arm(c, [])
    write_arm(b, [])
    path = paired.episode_dir(c, paired.official_jobs()[0]) / "episode_result.json"
    result = json.loads(path.read_text())
    result["host_final_success"] = True
    path.write_text(json.dumps(result))
    report = paired.comparison(c, b)
    assert report["all"]["host"]["wins"] == report["all"]["candidate_metrics"]["missed_finish"] == 1
    assert report["all"]["strict"]["wins"] == 0
    result["driver"]["chat"]["temperature"] = 0.1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match=r"driver.chat.temperature=.*official value"):
        paired.comparison(c, b)


def test_identical_wrong_protocols_and_unverified_archives(tmp_path):
    c, b = tmp_path / "candidate", tmp_path / "baseline"
    write_arm(c, [])
    write_arm(b, [])
    first = paired.official_jobs()[0]
    for root in (c, b):
        path = paired.episode_dir(root, first) / "server.json"
        cfg = json.loads(path.read_text())
        cfg["budgets"]["wall_time_s"] = 720
        path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=r"budgets.wall_time_s=720"):
        paired.comparison(c, b)
    path = paired.episode_dir(c, first) / "server.json"
    path.unlink()
    with pytest.raises(ValueError, match="unverified evaluation protocol; missing server.json"):
        paired.comparison(c, b)


@pytest.mark.parametrize(("filename", "field", "value"), [
    ("result.json", "completion_gate", False),
    ("episode_result.json", "enable_thinking", "off"),
    ("episode_result.json", "top_p", 0.9),
])
def test_protocol_comes_from_real_episode_fields(tmp_path, filename, field, value):
    write_arm(tmp_path, [])
    job = paired.official_jobs()[0]
    path = paired.episode_dir(tmp_path, job) / filename
    evidence = json.loads(path.read_text())
    settings = evidence["driver"]["chat"] if filename == "episode_result.json" else evidence
    settings[field] = value
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match=field):
        paired.read_arm(tmp_path, [job])
