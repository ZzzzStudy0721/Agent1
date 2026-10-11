"""Decision routing guardrail tests (WBS 4.4, v2): pure-function checks need no
LLM calls; one live round checks that a decision keeps the interview open.

Usage: python tests/test_followup.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

import agent
from langchain_core.messages import HumanMessage
import pytest

TOPICS = ["话题A：说明A", "话题B：说明B", "话题C：说明C"]


def test_valid_topic_index():
    # invalid index falls back to the first uncovered topic
    assert agent._valid_topic_index(99, TOPICS, []) == 1
    assert agent._valid_topic_index(1, TOPICS, [1]) == 2
    assert agent._valid_topic_index(3, TOPICS, [1, 2]) == 3
    # all covered -> 0
    assert agent._valid_topic_index(1, TOPICS, [1, 2, 3]) == 0


def test_sanitize_decision():
    # switch_topic with no uncovered topic left -> end
    d = agent._sanitize_decision(agent.Decision(action="switch_topic"), TOPICS, [1, 2, 3])
    assert d.action == "end"
    # switch_topic pointing at a covered topic -> first uncovered one
    d = agent._sanitize_decision(
        agent.Decision(action="switch_topic", topic_index=1), TOPICS, [1]
    )
    assert d.topic_index == 2
    # end passes through untouched
    d = agent._sanitize_decision(agent.Decision(action="end"), TOPICS, [])
    assert d.action == "end"


def test_followup_without_a_topic_anchor_opens_one():
    """开局（current_topic == 0）的 followup 必须强制改成开话题。

    否则追问会落到「自由话题」分支：既不受话题锚点约束，也不进 covered，
    开局连问 MAX_FOLLOWUPS 轮才被护栏强制切走。同一个输入下 LLM 有时选
    switch_topic、有时选 followup（实测两种都出现过），不能靠模型自觉。
    """
    d = agent._sanitize_decision(
        agent.Decision(action="followup"), TOPICS, [], current_topic=0, topic_rounds=0
    )
    assert d.action == "switch_topic"
    assert d.topic_index == 1, "开局必须落在第一个未覆盖话题上"
    # 即使模型自己填了个 topic_index，也以未覆盖的第一个为准
    d = agent._sanitize_decision(
        agent.Decision(action="followup", topic_index=3),
        TOPICS,
        [1],
        current_topic=0,
        topic_rounds=0,
    )
    assert d.action == "switch_topic"
    assert d.topic_index == 2
    # 话题全被覆盖时没有话题可开，直接结束
    d = agent._sanitize_decision(
        agent.Decision(action="followup"), TOPICS, [1, 2, 3], current_topic=0, topic_rounds=0
    )
    assert d.action == "end"


def test_followup_cap_guardrail():
    """A followup request past MAX_FOLLOWUPS on the current topic is forced to
    switch to an uncovered topic (or end when none is left)."""
    # below the cap: followup passes through untouched
    d = agent._sanitize_decision(
        agent.Decision(action="followup"), TOPICS, [], current_topic=1, topic_rounds=2
    )
    assert d.action == "followup"
    # at the cap: followup is forced into switch_topic, never back to topic 1
    d = agent._sanitize_decision(
        agent.Decision(action="followup"), TOPICS, [], current_topic=1, topic_rounds=3
    )
    assert d.action == "switch_topic"
    assert d.topic_index != 1, "forced switch must leave the current topic"
    assert d.topic_index in (2, 3)
    # the forced target is always an uncovered topic
    d = agent._sanitize_decision(
        agent.Decision(action="followup"), TOPICS, [1, 2], current_topic=1, topic_rounds=3
    )
    assert d.topic_index == 3
    # no topic left to switch to -> end
    d = agent._sanitize_decision(
        agent.Decision(action="followup"), TOPICS, [2, 3], current_topic=1, topic_rounds=5
    )
    assert d.action == "end"


def test_route_start_guardrails():
    base = agent.init_state(TOPICS)
    # round cap forces wrap before any LLM call
    s = {**base, "round_count": agent.MAX_ROUNDS}
    assert agent.route_start(s) == "wrap"
    # all topics covered forces wrap
    s = {**base, "covered_topics": [1, 2, 3]}
    assert agent.route_start(s) == "wrap"
    # otherwise go to the decision node
    assert agent.route_start(base) == "decision"


def test_route_after_decision():
    base = agent.init_state(TOPICS)
    # end decision wraps
    s = {**base, "decision": {"action": "end"}}
    assert agent.route_after_decision(s) == "wrap"
    # otherwise route to interviewer
    s = {**base, "decision": {"action": "followup"}}
    assert agent.route_after_decision(s) == "interviewer"
    s = {**base, "decision": {"action": "switch_topic", "topic_index": 2}}
    assert agent.route_after_decision(s) == "interviewer"


@pytest.mark.live
def test_live_short_answer_round():
    # one live round: short answer, graph must return one question and stay open
    graph = agent.build_turn_graph()
    state = agent.init_state(TOPICS)
    state["messages"] = [HumanMessage(content="用了 YOLOv8n。")]
    result = graph.invoke(state)
    print(f"[live round] output: {result['output'][:100]!r}")
    assert result["output"], "empty output"
    assert result["round_count"] == 1
    assert not result["finished"], "interview should not end after one round"
    assert result["messages"][-1].type == "ai"


if __name__ == "__main__":
    test_valid_topic_index()
    test_sanitize_decision()
    test_followup_without_a_topic_anchor_opens_one()
    test_followup_cap_guardrail()
    test_route_start_guardrails()
    test_route_after_decision()
    test_live_short_answer_round()
    print("\nFollow-up / routing test passed")
