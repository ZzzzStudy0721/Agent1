"""Evaluation module unit tests (non-live): rubric template + summary math.

Usage: python tests/test_eval.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

from pydantic import ValidationError

import judge


def test_judge_prompt_anchors():
    prompt = judge.JUDGE_PROMPT.format(topic="话题A：说明", history="无", question="测试问题")
    for key in ("relevance", "specificity", "depth", "evidence", "1=", "5="):
        assert key in prompt, f"missing rubric anchor {key!r}"


def test_judge_prompt_keeps_dimensions_independent():
    """校准发现 judge 曾把「跑题」重复扣在具体性上。

    具体性只问字面指向是否明确；跑题归相关性、只能答是/否归深挖力。
    prompt 里必须写死这条边界，否则同一缺点会被扣两次。
    """
    prompt = judge.JUDGE_PROMPT.format(topic="话题A：说明", history="无", question="测试问题")
    assert "互相独立" in prompt
    assert "不要因为问题跑题、重复、或只能答是/否而压低这一维" in prompt


def test_judge_verdict_bounds():
    v = judge.JudgeVerdict(relevance=5, specificity=3, depth=1, evidence="原话", reason="ok")
    assert v.relevance == 5
    for bad in (0, 6):
        try:
            judge.JudgeVerdict(relevance=bad, specificity=3, depth=3, evidence="原话", reason="x")
            raise AssertionError("score out of range accepted")
        except ValidationError:
            pass


def test_summarize_pass_rates():
    vs = [
        judge.JudgeVerdict(relevance=5, specificity=4, depth=3, evidence="a", reason="a"),
        judge.JudgeVerdict(relevance=2, specificity=3, depth=5, evidence="b", reason="b"),
    ]
    s = judge.summarize(vs)
    assert s["n"] == 2
    assert s["relevance_mean"] == 3.5
    assert s["relevance_pass"] == 0.5
    assert s["depth_pass"] == 0.5
    assert judge.summarize([]) == {"n": 0}


# ---------- 证据锚点：分数之外的第二个可验证维度 ----------


def _verdict(evidence: str) -> judge.JudgeVerdict:
    return judge.JudgeVerdict(
        evidence=evidence, relevance=4, specificity=4, depth=4, reason="理由"
    )


def test_evidence_grounded_when_quoted_from_the_transcript():
    history = "面试官: 请介绍你的毕设。\n候选人: 我用了 YOLOv8n，帧率 35FPS。"
    question = "请具体说明模型选型"

    assert judge.evidence_is_grounded(
        _verdict("我用了 YOLOv8n，帧率 35FPS。"), history, question
    )


def test_fabricated_evidence_is_caught():
    """judge 编一段读起来像原文的引文时，这个检查必须抓出来。

    否则 evidence 只是一个没人核对的多余字段。
    """
    history = "面试官: 请介绍你的毕设。\n候选人: 我用了 YOLOv8n，帧率 35FPS。"

    assert not judge.evidence_is_grounded(
        _verdict("候选人说他的模型精度达到 99.9%"), history, "请具体说明模型选型"
    )


def test_evidence_matching_tolerates_whitespace():
    """引文里的换行/空格与原文不一致不该判为编造。"""
    history = "面试官: 请介绍你的毕设。 候选人: 我用了 YOLOv8n。"

    assert judge.evidence_is_grounded(_verdict("我用了\nYOLOv8n。"), history, "")


def test_evidence_may_quote_the_question_itself():
    """低分问题（空泛、跑题）的证据往往就是问题原文。"""
    assert judge.evidence_is_grounded(
        _verdict("说说你的亮点吧。"), "无", "说说你的亮点吧。"
    )
    assert not judge.evidence_is_grounded(_verdict(""), "无", "说说你的亮点吧。")


if __name__ == "__main__":
    test_judge_prompt_anchors()
    test_judge_prompt_keeps_dimensions_independent()
    test_judge_verdict_bounds()
    test_summarize_pass_rates()
    test_evidence_grounded_when_quoted_from_the_transcript()
    test_fabricated_evidence_is_caught()
    test_evidence_matching_tolerates_whitespace()
    test_evidence_may_quote_the_question_itself()
    print("\nEvaluation unit tests passed")
