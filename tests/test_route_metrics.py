"""决策路由指标的纯逻辑测试（不调 LLM）。

覆盖：动作占比计算、含糊场景追问率必须高于 good 的判定、
缺失场景与浮点边界。
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

import route_metrics as rm  # noqa: E402


def test_route_rates_counts_known_actions():
    r = rm.route_rates(["followup", "followup", "switch_topic", "end"])
    assert r["n"] == 4
    assert r["followup"] == 0.5
    assert r["switch_topic"] == 0.25
    assert r["end"] == 0.25


def test_route_rates_ignores_unknown_and_empty():
    assert rm.route_rates([])["n"] == 0
    assert rm.route_rates([])["followup"] == 0.0
    r = rm.route_rates(["followup", None, "bogus"])
    assert r["n"] == 1
    assert r["followup"] == 1.0


def test_sensitivity_passes_when_hard_answers_trigger_more_followups():
    verdict = rm.sensitivity_verdict(
        {
            "good": {"followup": 0.2},
            "vague": {"followup": 0.6},
            "evasive": {"followup": 0.5},
        }
    )
    assert verdict["ok"] is True
    assert verdict["failures"] == []


def test_sensitivity_fails_when_gap_is_too_small():
    verdict = rm.sensitivity_verdict(
        {
            "good": {"followup": 0.5},
            "vague": {"followup": 0.55},
            "evasive": {"followup": 0.52},
        }
    )
    assert verdict["ok"] is False
    assert len(verdict["failures"]) == 2


def test_sensitivity_fails_when_good_is_missing():
    verdict = rm.sensitivity_verdict({"vague": {"followup": 0.9}})
    assert verdict["ok"] is False
    assert "good" in verdict["failures"][0]


def test_sensitivity_fails_when_hard_scenario_is_missing():
    verdict = rm.sensitivity_verdict({"good": {"followup": 0.2}})
    assert verdict["ok"] is False
    assert any("vague" in f for f in verdict["failures"])


def test_sensitivity_margin_is_inclusive():
    """正好等于 good + margin 应当算通过，浮点误差不能把它判失败。"""
    verdict = rm.sensitivity_verdict(
        {
            "good": {"followup": 0.3},
            "vague": {"followup": 0.3 + rm.DEFAULT_MARGIN},
            "evasive": {"followup": 0.3 + rm.DEFAULT_MARGIN},
        }
    )
    assert verdict["ok"] is True


# ---------- 追问饱和率 ----------


def _round(topic, action):
    return {"topic": topic, "decision": {"action": action}}


def test_saturation_counts_followups_per_topic():
    rounds = [
        _round("A", "switch_topic"),
        _round("A", "followup"),
        _round("A", "followup"),
        _round("B", "switch_topic"),
        _round("B", "followup"),
    ]
    s = rm.followup_saturation(rounds, max_followups=3)
    assert s["topics"] == 2
    assert s["per_topic"] == {"A": 2, "B": 1}
    assert s["saturated"] == 0
    assert s["mean_followups"] == 1.5


def test_saturation_flags_topics_that_hit_the_cap():
    rounds = [
        _round("A", "switch_topic"),
        _round("A", "followup"),
        _round("A", "followup"),
        _round("A", "followup"),
        _round("B", "switch_topic"),
        _round("B", "followup"),
    ]
    s = rm.followup_saturation(rounds, max_followups=3)
    assert s["saturated"] == 1
    assert s["saturation_rate"] == 0.5


def test_saturation_handles_empty_rounds():
    s = rm.followup_saturation([], max_followups=3)
    assert s == {
        "topics": 0,
        "saturated": 0,
        "saturation_rate": 0.0,
        "mean_followups": 0.0,
        "per_topic": {},
    }


def test_saturation_verdict_passes_when_hard_scenarios_saturate():
    verdict = rm.saturation_verdict(
        {
            "good": {"saturation_rate": 0.0},
            "vague": {"saturation_rate": 1.0},
            "evasive": {"saturation_rate": 0.8},
        }
    )
    assert verdict["ok"] is True


def test_saturation_verdict_fails_when_gap_is_too_small():
    verdict = rm.saturation_verdict(
        {
            "good": {"saturation_rate": 0.5},
            "vague": {"saturation_rate": 0.6},
            "evasive": {"saturation_rate": 0.55},
        }
    )
    assert verdict["ok"] is False
    assert len(verdict["failures"]) == 2


def test_saturation_verdict_requires_good():
    verdict = rm.saturation_verdict({"vague": {"saturation_rate": 1.0}})
    assert verdict["ok"] is False


# ---------- 多次运行聚合 ----------


def test_aggregate_runs_reports_spread_and_median():
    s = rm.aggregate_runs([0.33, 0.8, 0.5])
    assert s["n"] == 3
    assert s["median"] == 0.5
    assert s["min"] == 0.33
    assert s["max"] == 0.8
    assert s["spread"] == 0.47


def test_aggregate_runs_median_of_even_count():
    assert rm.aggregate_runs([0.2, 0.4, 0.6, 1.0])["median"] == 0.5


def test_aggregate_runs_keeps_original_order_in_values():
    s = rm.aggregate_runs([0.8, 0.33])
    assert s["values"] == [0.8, 0.33]


def test_aggregate_runs_rejects_empty():
    try:
        rm.aggregate_runs([])
        raise AssertionError("空列表应报错")
    except ValueError:
        pass


# ---------- 重复运行编排 ----------


def _scenarios():
    return [("good", ["good"]), ("vague", ["vague"]), ("evasive", ["evasive"])]


def _runner_by_name():
    """good 不追问；vague/evasive 追满 3 轮。"""

    def runner(answers):
        name = answers[0]
        n = 0 if name == "good" else 3
        rounds = [{"topic": "T1", "decision": {"action": "switch_topic"}}]
        rounds += [{"topic": "T1", "decision": {"action": "followup"}}] * n
        actions = ["switch_topic"] + ["followup"] * n + ["end"]
        return rounds, actions

    return runner


def test_repeat_route_runs_aggregates_and_counts_margin_passes():
    out = rm.repeat_route_runs(2, _scenarios(), _runner_by_name())

    assert out["runs"] == 2
    assert len(out["per_run"]) == 2
    assert out["summary"]["good"]["followup"]["median"] == 0.0
    assert out["summary"]["vague"]["followup"]["median"] == 0.6
    assert out["summary"]["vague"]["saturation"]["median"] == 1.0
    assert out["summary"]["good"]["saturation"]["median"] == 0.0
    assert out["checks"] == {
        "runs": 2,
        "followup_margin_ok": 2,
        "saturation_margin_ok": 2,
    }


def test_repeat_route_runs_counts_failed_margins():
    def runner(answers):
        rounds = [{"topic": "T1", "decision": {"action": "followup"}}] * 3
        return rounds, ["followup"] * 4

    out = rm.repeat_route_runs(3, _scenarios(), runner)

    assert out["checks"]["followup_margin_ok"] == 0
    assert out["checks"]["saturation_margin_ok"] == 0


def test_repeat_route_runs_calls_on_run_for_each_scenario_and_run():
    seen = []

    def on_run(i, name, snap):
        seen.append((i, name, snap["followup_rate"]))

    rm.repeat_route_runs(2, _scenarios(), _runner_by_name(), on_run=on_run)

    assert [(i, name) for i, name, _ in seen] == [
        (1, "good"),
        (1, "vague"),
        (1, "evasive"),
        (2, "good"),
        (2, "vague"),
        (2, "evasive"),
    ]
    assert seen[1][2] == 0.6


def test_repeat_route_runs_uses_the_passed_scenarios_only():
    """不隐式依赖 eval_judge 的全局 SCENARIOS，方便在测试里换数据集。"""
    out = rm.repeat_route_runs(
        1, [("good", ["good"]), ("vague", ["vague"])], _runner_by_name()
    )

    assert set(out["summary"]) == {"good", "vague"}
    assert out["per_run"][0]["vague"]["followup_rate"] == 0.6


if __name__ == "__main__":
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for _, fn in tests:
        fn()
    print(f"\n{len(tests)} route-metric tests passed")
