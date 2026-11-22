"""评测报告渲染的测试（不调 LLM）。

报告是这套评测的最终交付物；这里的重点是「重复运行分布」章节
必须真的写进报告，而不是只在控制台打印。
"""
import os
import sys
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

import eval_judge  # noqa: E402
import route_metrics  # noqa: E402


def _results():
    verdict = SimpleNamespace(
        relevance=5, specificity=5, depth=4, evidence="证据在原文", reason="理由"
    )
    return {
        "good": [
            {
                "topic": "话题A",
                "question": "问题？",
                "history": "证据在原文",
                "decision": {"action": "switch_topic", "topic_index": 1},
                "verdict": verdict,
                "grounded": True,
            }
        ],
        "vague": [
            {
                "topic": "话题A",
                "question": "问题？",
                "history": "证据在原文",
                "decision": {"action": "followup"},
                "verdict": verdict,
                "grounded": True,
            }
        ],
        "evasive": [
            {
                "topic": "话题A",
                "question": "问题？",
                "history": "证据在原文",
                "decision": {"action": "followup"},
                "verdict": verdict,
                "grounded": True,
            }
        ],
    }


def _repeat_summary():
    def agg(value):
        return route_metrics.aggregate_runs([value, value])

    return {
        "runs": 2,
        "per_run": [],
        "summary": {
            "good": {"followup": agg(0.4), "saturation": agg(0.2)},
            "vague": {"followup": agg(0.75), "saturation": agg(1.0)},
            "evasive": {"followup": agg(0.75), "saturation": agg(1.0)},
        },
        "checks": {
            "runs": 2,
            "followup_margin_ok": 2,
            "saturation_margin_ok": 2,
        },
    }


def _render(monkeypatch, tmp_path, repeat_summary):
    monkeypatch.setattr(eval_judge, "EVAL_DIR", str(tmp_path))
    results = _results()
    eval_judge.write_report(
        results,
        {name: [r["decision"]["action"] for r in rows] for name, rows in results.items()},
        {name: [{"topic": r["topic"], "decision": r["decision"]} for r in rows]
         for name, rows in results.items()},
        repeat_summary,
    )
    return (tmp_path / "report_judge.md").read_text(encoding="utf-8")


def test_report_contains_repeat_distribution_section(monkeypatch, tmp_path):
    text = _render(monkeypatch, tmp_path, _repeat_summary())

    assert "### 重复运行分布（2 次）" in text
    assert "| good | 40.0% | 40.0%–40.0% | 0.0% |" in text
    assert "2/2" in text
    # 追问率与饱和率两个 margin 都要写出来
    assert text.count("次运行成立") == 2


def test_report_without_repeats_has_no_distribution_section(monkeypatch, tmp_path):
    text = _render(monkeypatch, tmp_path, None)

    assert "### 重复运行分布" not in text
    assert "单次结果没有统计意义" in text
