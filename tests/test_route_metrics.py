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


if __name__ == "__main__":
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for _, fn in tests:
        fn()
    print(f"\n{len(tests)} route-metric tests passed")
