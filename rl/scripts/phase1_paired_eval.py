#!/usr/bin/env python3
"""Compare two archived libero_goal evaluations on the 60 official paired episodes.

Pass each model's run_jobs output root, benchmark directory, or split-worker
root. Specify --alternative greater or less to report a directional test
alongside the two-sided exact McNemar test (candidate relative to baseline).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import comb
import os
from pathlib import Path
from statistics import mean
import sys

EVAL = Path(__file__).resolve().parents[2] / "harness" / "eval"
sys.path.insert(0, str(EVAL))
from run_jobs import episode_dir, read_jobs  # noqa: E402

# Recorded by harness/eval/run_episode.sh, the driver and EpisodeServerState.public_manifest.
CHAT = {"temperature": 1.0, "top_p": 1.0, "enable_thinking": "on"}
BUDGETS = {"max_physical_actions": 150, "max_tool_calls": 600, "wall_time_s": 1080}


def official_jobs():
    return [job for job in read_jobs(EVAL / "tasks" / "libero_official_240.tsv") if job["suite"] == "libero_goal"]


def official_fields(path, section, recorded, expected):
    for field, required in expected.items():
        if field not in recorded:
            raise ValueError(f"{path}: unverified evaluation protocol; missing {section}.{field}")
        value = recorded[field]
        if value != required or isinstance(value, bool) != isinstance(required, bool):
            raise ValueError(f"{path}: {section}.{field}={value!r}; official value is {required!r}")


def read_arm(root, jobs):
    expected = {episode_dir(root, job).name: (int(job["task_id"]), int(job["seed"])) for job in jobs}
    episodes, protocol, coverage, models = {}, {}, Counter(), set()
    for parent, dirs, files in os.walk(root):
        # run_jobs moves failed attempts aside as <episode>.infra-<time>.
        dirs[:] = [d for d in dirs if ".infra-" not in d]
        if "episode_result.json" not in files:
            continue
        dirs.clear()
        directory = Path(parent)
        if directory.name not in expected:
            continue
        path = directory / "episode_result.json"
        result = json.loads(path.read_text())
        reason = result["termination_reason"]
        if reason in {"infrastructure_error", "wall_time_exhausted"} or result.get("error") or result.get("environment_error"):
            raise ValueError(f"{path}: contaminated evaluation ({reason}, wall limit or infrastructure fault)")
        key = (result["task_id"], result["seed"])
        if result["suite"] != "libero_goal" or key != expected[directory.name] or result["init_state_index"] != key[1]:
            raise ValueError(f"{path}: episode identity does not match the official task and initial state")
        if key in episodes:
            raise ValueError(f"Duplicate {key} under {root}: {path} and {episodes[key]['file']}")
        if result.get("libero_variant", "libero") != "libero" or result.get("libero_variant_info") or result.get("replay_prefix"):
            raise ValueError(f"{path}: modified LIBERO task, initial state, or replay prefix")
        host, finish = result["host_final_success"], result["agent_finished"]
        if type(host) is not bool or type(finish) is not bool:
            raise ValueError(f"{path}: missing boolean host_final_success or agent_finished")
        driver = result["driver"] if "driver" in result else result["codex"]
        if driver.get("killed_at_deadline"):
            raise ValueError(f"{path}: driver killed at deadline")
        # The configured 60-request cap is observable when the driver reaches it.
        if driver["requests"] > 60 or (reason == "request_cap_exhausted" and driver["requests"] != 60):
            raise ValueError(f"{path}: {reason} after {driver['requests']} requests conflicts with the 60-request budget")
        server_path, info_path = directory / "result.json", directory / "server.json"
        for evidence in (server_path, info_path):
            if not evidence.is_file():
                raise ValueError(f"{directory}: unverified evaluation protocol; missing {evidence.name}")
        server = json.loads(server_path.read_text())
        if server.get("wall_time_expired") or server.get("finalize_error"):
            raise ValueError(f"{server_path}: contaminated evaluation (wall limit or finalize error)")
        official_fields(server_path, "host", server, {"completion_gate": True, "wall_time_expired": False})
        budgets = json.loads(info_path.read_text()).get("budgets") or {}
        official_fields(info_path, "budgets", budgets, BUDGETS)
        official_fields(path, "driver.chat", driver.get("chat") or {}, CHAT)
        models.add(result["model"])
        settings = {k: result[k] for k in ("api", "driver_profile", "tool_mode", "reasoning_effort", "inline_task",
                                           "context_window", "context_policy", "runtime_tool_contract") if k in result}
        settings.update(chat=driver["chat"], completion_gate=server["completion_gate"], budgets=budgets)
        for k, v in settings.items():
            if k in protocol and protocol[k] != v:
                raise ValueError(f"{path}: inconsistent evaluation setting {k} within {root}")
            protocol[k] = v
            coverage[k] += 1
        episodes[key] = {
            "file": str(path), "host": host, "strict": host and finish, "missed_finish": host and not finish,
            "false_finish": finish and not host, "termination": reason, "gate_rejections": result["gate_rejections"],
            "action_requests": result["action_requests"], "executed_actions": result.get("executed_actions"),
            "requests": driver["requests"], "tokens": driver["usage"]["total_tokens"],
            "output_tokens": driver["usage"].get("output_tokens"), "wall_s": result["wall_time_s"],
            "instruction": result.get("task"),
        }
    missing = [key for key in expected.values() if key not in episodes]
    if missing:
        raise ValueError(f"{root}: missing {len(missing)} official task/seed pairs: {missing}")
    if len(models) != 1:
        raise ValueError(f"{root}: mixed served model IDs: {sorted(models)}")
    return episodes, {"root": str(root.resolve()), "served_model": models.pop(), "protocol": protocol,
                      "episodes_recording_protocol_field": dict(coverage)}


def paired_counts(candidate, baseline, metric, alternative):
    outcomes = Counter((c[metric], b[metric]) for c, b in zip(candidate, baseline))
    wins, losses = outcomes[True, False], outcomes[False, True]
    both, neither = outcomes[True, True], outcomes[False, False]
    n = wins + losses

    def tail(k):
        return sum(comb(n, i) for i in range(k + 1)) / 2**n

    return {"n": len(candidate), "candidate_successes": both + wins, "baseline_successes": both + losses,
            "candidate_rate": (both + wins) / len(candidate), "baseline_rate": (both + losses) / len(candidate),
            "wins": wins, "losses": losses, "ties": both + neither, "both_success": both, "both_failure": neither,
            "net_wins": wins - losses, "difference_pp": 100 * (wins - losses) / len(candidate),
            "two_sided_p": min(1.0, 2 * tail(min(wins, losses))),
            "one_sided_alternative": alternative,
            "one_sided_p": None if alternative is None else tail(losses if alternative == "greater" else wins)}


def arm_metrics(rows):
    fields = ("gate_rejections", "action_requests", "executed_actions", "requests", "tokens", "output_tokens", "wall_s")
    measured = {f: [r[f] for r in rows if r[f] is not None] for f in fields}
    return {"missed_finish": sum(r["missed_finish"] for r in rows), "false_finish": sum(r["false_finish"] for r in rows),
            "terminations": dict(Counter(r["termination"] for r in rows)),
            "gate_rejections_total": sum(measured["gate_rejections"]) if len(measured["gate_rejections"]) == len(rows) else None,
            "mean": {f: mean(values) if values else None for f, values in measured.items()},
            "episodes_measured": {f: len(v) for f, v in measured.items()}}


def comparison(candidate_root, baseline_root, alternative=None, candidate_name=None, baseline_name=None):
    if candidate_root.resolve() == baseline_root.resolve():
        raise ValueError("Candidate and baseline must identify separate evaluation outputs")
    jobs = official_jobs()
    candidate, c_info = read_arm(candidate_root, jobs)
    baseline, b_info = read_arm(baseline_root, jobs)
    for field in c_info["protocol"].keys() & b_info["protocol"].keys():
        if c_info["protocol"][field] != b_info["protocol"][field]:
            raise ValueError(f"Candidate and baseline inference protocols differ on {field}")
    keys = [(int(j["task_id"]), int(j["seed"])) for j in jobs]
    for key in keys:
        if (candidate[key]["instruction"] is not None and baseline[key]["instruction"] is not None
                and candidate[key]["instruction"] != baseline[key]["instruction"]):
            raise ValueError(f"Candidate and baseline task instructions differ for {key}")

    def summarize(pairs):
        c, b = [candidate[k] for k in pairs], [baseline[k] for k in pairs]
        return {**{m: paired_counts(c, b, m, alternative) for m in ("host", "strict")},
                "candidate_metrics": arm_metrics(c), "baseline_metrics": arm_metrics(b)}

    return {"candidate": {**c_info, "name": candidate_name or candidate_root.name},
            "baseline": {**b_info, "name": baseline_name or baseline_root.name},
            "task_list": str(EVAL / "tasks" / "libero_official_240.tsv"),
            "all": summarize(keys), "by_task": {str(t): summarize([k for k in keys if k[0] == t]) for t in range(10)},
            "pairs": [{"task_id": t, "seed": s, "candidate": candidate[t, s], "baseline": baseline[t, s]} for t, s in keys]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate-name")
    p.add_argument("--baseline-name")
    p.add_argument("--alternative", choices=("greater", "less"), help="direction chosen before inspecting the comparison")
    p.add_argument("--out", type=Path, help="JSON file; default is standard output")
    args = p.parse_args()
    report = comparison(args.candidate, args.baseline, args.alternative, args.candidate_name, args.baseline_name)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
