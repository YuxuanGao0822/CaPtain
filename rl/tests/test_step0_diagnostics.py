import json
from types import SimpleNamespace

import pytest
import torch

from scripts import step0_offline_audit as audit


def test_gradient_preflight_rejects_an_occupied_physical_card(monkeypatch):
    def smi(command, **kwargs):
        assert command == ["nvidia-smi", "-i", "2", "-q", "-x"]
        return SimpleNamespace(stdout=("<nvidia_smi_log><gpu><uuid>GPU-a</uuid>"
                                       "<pci><pci_bus_id>00000000:04:00.0</pci_bus_id></pci>"
                                       "<processes><process_info><pid>123</pid></process_info></processes>"
                                       "</gpu></nvidia_smi_log>"))
    monkeypatch.setattr(audit.subprocess, "run", smi)
    device, evidence = audit._idle_gradient_device(2)
    assert device is None
    assert evidence["reason"] == "physical_gpu_occupied_or_process_list_unavailable"


def test_gradient_scale_uses_independent_group_gradients():
    measured = audit._gradient_metrics([torch.tensor([1.0]), torch.tensor([3.0])])
    assert measured["batch_mean_grad_norm"] == 2
    assert measured["trace_cov_S"] == 2
    assert measured["B_noise_plugin"] == 0.5
    assert measured["B_noise_unbiased_mccandlish"] == pytest.approx(2 / 3)
    zero = audit._gradient_metrics([torch.zeros(2), torch.zeros(2)])
    assert zero["B_noise_plugin"] is None
    assert zero["B_noise_unbiased_mccandlish"] is None


def test_zero_perception_mass_and_undefined_mass_are_distinct():
    def row(i, n_perc, n_phys, advantage):
        return {"meta": {"sid": "s", "finish_type": "none", "called_finish": False},
                "row": {"req_type": "move", "req_perc": n_perc, "req_phys": n_phys, "req_phys_bad": 0},
                "request_index": i, "is_lingering_solved": True, "a_scaled": advantage,
                "a_final": advantage, "a_step": 0, "a_macro": advantage}

    recs = [row(1, 1, 0, 1.0), row(2, 0, 1, -3.0)]
    result = audit._tier1_stability_metrics({"records": recs})
    assert result["pure_perception_abs_mass_share"] == 0.25
    assert result["completion_length_missing"] == 2
    assert audit._tier1_stability_metrics({"records": [row(1, 1, 0, 0.0)]})["pure_perception_abs_mass_share"] is None


def test_subaction_audit_respects_state_gaps_and_units(tmp_path):
    def episode(name, unit, missing_middle):
        path = tmp_path / name
        path.mkdir()
        def write(filename, rows):
            (path / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))

        def snapshot(distance):
            return {"eef": [0.1, 0.2, 0.3], "goal_states": {
                "g0": {"satisfied": False, "distance_unit": unit, "distance_to_goal": distance}}}

        write("hidden_request_marks.jsonl", [{"call_index": 0, "request_index": 1, **snapshot(0.25)}])
        write("calls.jsonl", [{"call_index": i, "consumes_action": True, "executed": True,
                               "name": "move_to", "success": i != 2} for i in (1, 2, 3)])
        posts = [{"call_index": i, "capability": "move_to", **snapshot(value)}
                 for i, value in enumerate((0.05, 0.03, 0.25), 1)]
        if missing_middle:
            posts[1] = {"call_index": 2, "capability": "move_to", "error": "unavailable"}
        write("hidden_object_audit.jsonl", posts)
        return {"_resolved_ep_dir": str(path), "verdict": "success"}

    result = audit._audit_kinematic_subaction_traces([{"rollouts": [
        episode("gap", "m", True), episode("linear", "m", False), episode("hinge", "normalized", False)]}])
    assert result["multi_phys_with_goal_dist_trace"] == result["pos_then_neg_1cm_cancellation_reqs"] == 1
    assert result["intra_request_goal_progress_std_normalized"]["n"] == 1
    assert result["field_coverage"]["executed_with_pre_and_post_3d_state"] == 7
    assert result["physical_calls_with_exact_post_3d_state"] == 8
