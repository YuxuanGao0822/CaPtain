from scripts import step0_offline_audit as audit


def test_causality_report_shows_disagreements_and_snapshot_age():
    scored = {
        "total_live_requests": 12,
        "causality_violations": 3,
        "replay_vs_logged_adv_pairs": 0,
        "replay_vs_logged_adv_pearson": None,
        "unresolved_finish_events": 1,
        "requests_without_response_id": 2,
        "episodes_without_keyed_advantage": 1,
        "reference_critic_step": 12,
        "critic_snapshot_by_round": {1: 0, 8: 0},
    }
    empty = audit._anchor_heterogeneity_stats({"records": []})
    report = audit._render_report_01(scored, empty, empty, empty, empty)
    assert "发现 3 处历史感知标志不一致" in report
    assert "| 8 | 0 | 最近可得的更早快照 |" in report
    assert "| 日志与回放优势的 Pearson 相关 | 未测 |" in report


def test_trace_report_distinguishes_zero_events_from_missing_comparisons():
    stats = {"multi_phys_with_goal_dist_trace": 0, "pos_then_neg_1cm_cancellation_reqs": 0}
    assert "缺少可解释进展抵消率的分母" in audit._render_report_07(stats)
    stats["multi_phys_with_goal_dist_trace"] = 4
    report = audit._render_report_07(stats)
    assert "有 4 个请求可评估目标距离的先后变化，其中 0 个" in report
