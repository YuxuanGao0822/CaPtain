import copy

import pytest

from scripts.phase1_pair import check_pair


def arms():
    c1 = {
        "gigpo_spec": {"step_mode": "boot", "omega": 1.0}, "lr": 2.5e-6,
        "train_gpus": [0], "policy_port": 8500, "policy_workers": [],
        "rollout_nodes": ["a"], "nodes": {"a": {"egl": "1", "raw_record_dir": "/data/c1"}},
    }
    b2 = copy.deepcopy(c1)
    b2.update(train_gpus=[2], policy_port=8700)
    b2["nodes"]["a"].update(egl="3", raw_record_dir="/data/b2")
    b2["gigpo_spec"]["step_mode"] = "mc"
    return c1, b2


def test_placement_changes_preserve_controlled_comparison():
    check_pair(*arms())


def test_rejects_different_sample_budgets_and_training_settings():
    c1, b2 = arms()
    b2["nodes"]["a"]["policy_workers"] = ["http://localhost:8700", "http://localhost:8701"]
    with pytest.raises(ValueError, match="policy_worker_counts"):
        check_pair(c1, b2)
    c1, b2 = arms()
    b2["gigpo_spec"]["omega"] = 0.0
    with pytest.raises(ValueError, match="gigpo_spec"):
        check_pair(c1, b2)
