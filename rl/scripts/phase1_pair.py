"""Check the approved C1/B2 training configs against the single-variable experiment."""
import argparse
import json
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_DIR))
import fresh_run


def experiment_config(config):
    """Drop per-arm storage, placement and port assignments while retaining training controls."""
    placement = {"run_dir", "live_dir", "raw_record_dir", "full_state_dir", "train_gpus",
                 "policy_port", "proxy_port", "env_port", "master_port", "sam3_url", "molmo_url", "policy_workers"}
    node_placement = {"egl", "policy_workers", "sam3_url", "molmo_url", "raw_record_dir"}
    result = {k: v for k, v in config.items() if k not in placement}
    result["nodes"] = {name: {k: v for k, v in node.items() if k not in node_placement}
                       for name, node in config["nodes"].items()}
    result["trainer_gpu_count"] = len(config["train_gpus"])
    result["policy_worker_counts"] = {
        node: len(fresh_run.policy_urls(config, node)) for node in config["rollout_nodes"]
    }
    return result


def check_pair(boot, mc):
    left, right = experiment_config(boot), experiment_config(mc)
    if left["gigpo_spec"]["step_mode"] != "boot" or right["gigpo_spec"]["step_mode"] != "mc":
        raise ValueError("C1 must use boot and B2 must use mc")
    right["gigpo_spec"] = {**right["gigpo_spec"], "step_mode": "boot"}
    differences = [key for key in left.keys() | right.keys()
                   if key not in left or key not in right or left[key] != right[key]]
    if differences:
        raise ValueError(f"uncontrolled experiment differences: {sorted(differences)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c1", type=Path)
    parser.add_argument("b2", type=Path)
    args = parser.parse_args()
    c1, b2 = [fresh_run.normalize_config(fresh_run.load_config(p)) for p in (args.c1, args.b2)]
    check_pair(c1, b2)
    print(json.dumps({"algorithm_difference": {"gigpo_spec.step_mode": ["boot", "mc"]},
                      "rounds_per_arm": c1["max_steps"], "group_size": c1["stream_group_size"]}))


if __name__ == "__main__":
    main()
