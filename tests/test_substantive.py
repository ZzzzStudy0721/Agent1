"""回答充分性硬规则的测试（不调 LLM）。

这条规则存在的理由：LLM 决策会把「候选人答不出来」读成「话题聊透了」，
实测含糊回答的追问率反而低于充分回答。这里用确定性规则兜住。

覆盖：短回答/回避话术必须触发追问，充分回答不能误伤，
以及 decision_node 在命中规则时不调用 LLM。
"""
import os
import sys
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

import agent  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402


# ---------- 纯规则 ----------


def test_short_answer_needs_followup():
    assert agent._needs_followup("用了 YOLOv8。")
    assert agent._needs_followup("应该还行。")


def test_vague_marker_needs_followup_even_when_long_enough():
    """回避话术可能凑够字数，仍要识别出来。"""
    answer = "当时时间比较紧，主要是老师带着做的，细节方面其实没怎么管。"
    assert len(answer) > agent.MIN_SUBSTANTIVE_CHARS
    assert agent._needs_followup(answer)


def test_substantive_answer_does_not_trigger():
    answers = [
        "我对比了 Faster R-CNN、YOLOv5s/n 和 YOLOv8n，最终选 YOLOv8n，帧率 35FPS 且精度最高。",
        "车辆计数采用虚拟检测线算法，配合最小尺寸过滤、有效区域掩码、Track ID 去重，"
        "计数误差控制在 3.5% 以内。",
        "系统用 PyQt5 做界面，Flask 提供接口，模型用 ONNX 导出加速推理。",
    ]
    for answer in answers:
        assert not agent._needs_followup(answer), answer


def test_empty_answer_is_not_claimed_by_the_rule():
    """没有回答的情况交给 LLM 与 sanitize，不在这里一刀切。"""
    assert not agent._needs_followup("")
    assert not agent._needs_followup("   \n  ")


def test_whitespace_does_not_inflate_length():
    """字数按去掉空白后算，防止用空格凑长度绕过规则。"""
    padded = "还行" + " " * 40
    assert agent._needs_followup(padded)


# ---------- 接入 decision_node ----------


class _CountingLLM:
    """记录 invoke 次数；一旦被调用就返回 switch_topic。"""

    def __init__(self):
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        self.calls += 1
        return agent.Decision(action="switch_topic", topic_index=2)


def _state(answer: str, **over):
    base = agent.init_state(["话题A：说明A", "话题B：说明B", "话题C：说明C"])
    base.update(
        {
            "messages": [AIMessage(content="问题？"), HumanMessage(content=answer)],
            "current_topic": 1,
            "topic_round_count": 0,
            "round_count": 1,
        }
    )
    base.update(over)
    return base


def test_short_answer_bypasses_the_llm(monkeypatch):
    llm = _CountingLLM()
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)

    out = agent.decision_node(_state("用了 YOLOv8。"))

    assert out["decision"]["action"] == "followup"
    assert llm.calls == 0, "命中硬规则时不该调用 LLM"


def test_substantive_answer_still_asks_the_llm(monkeypatch):
    llm = _CountingLLM()
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)

    out = agent.decision_node(
        _state("车辆计数用虚拟检测线算法，配四重过滤，计数误差 3.5% 以内。")
    )

    assert llm.calls == 1
    assert out["decision"]["action"] == "switch_topic"


def test_hard_rule_still_respects_the_followup_cap(monkeypatch):
    """追问到上限后，硬规则提出的 followup 必须被 sanitize 改写成换话题。"""
    llm = _CountingLLM()
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)

    out = agent.decision_node(
        _state("用了 YOLOv8。", topic_round_count=agent.MAX_FOLLOWUPS)
    )

    assert out["decision"]["action"] == "switch_topic"


if __name__ == "__main__":
    import inspect

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        if inspect.signature(fn).parameters:
            continue
        fn()
    print(f"\n{len(tests)} substantive-rule tests collected")
