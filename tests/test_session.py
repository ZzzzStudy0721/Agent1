"""会话落盘与单场评估的单元测试（非 live）。

Usage: python tests/test_session.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_core.messages import AIMessage, HumanMessage

import agent
import eval_session
import history
import judge


def test_build_turns_pairs_answers():
    state = {
        "messages": [
            AIMessage(content="介绍一下自己"),
            HumanMessage(content="我是应届生"),
            AIMessage(content="你毕设做了什么"),
            HumanMessage(content="YOLOv8 检测"),
        ],
        "turns": [
            {"round": 1, "action": "switch_topic", "topic": "自我介绍", "question": "介绍一下自己"},
            {"round": 2, "action": "followup", "topic": "毕设", "question": "你毕设做了什么"},
        ],
    }
    turns = agent._build_turns(state)
    assert [t["answer"] for t in turns] == ["我是应届生", "YOLOv8 检测"]


def test_build_turns_skips_leading_unpaired_message():
    """Harness 下候选人可能直接发消息开跑，那条消息没有对应的问题。"""
    state = {
        "messages": [
            HumanMessage(content="我先自我介绍（未经过问候语）"),
            AIMessage(content="你毕设做了什么"),
            HumanMessage(content="YOLOv8 检测"),
        ],
        "turns": [
            {"round": 1, "action": "switch_topic", "topic": "毕设", "question": "你毕设做了什么"},
        ],
    }
    turns = agent._build_turns(state)
    assert [t["answer"] for t in turns] == ["YOLOv8 检测"]


def test_build_turns_without_answers_yet():
    """最后一轮问完还没答时（理论上 wrap 前不会发生），也不能崩。"""
    state = {"messages": [AIMessage(content="q1")], "turns": [{"round": 1, "question": "q1"}]}
    turns = agent._build_turns(state)
    assert turns[0]["answer"] == ""


def test_save_and_load_session(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    path = history.save_session({
        "stamp": "20261011_2000",
        "time": "2026-10-11 20:00",
        "turns": [{"round": 1, "action": "followup", "question": "q", "answer": "a"}],
    })
    assert os.path.isfile(path)
    sessions = history.load_sessions()
    assert len(sessions) == 1
    assert sessions[0]["turns"][0]["action"] == "followup"
    assert sessions[0]["file"] == os.path.basename(path)


def test_save_session_never_raises(tmp_path, monkeypatch):
    """存档失败不能把面试收尾流程弄崩（调用方在 graph 节点里）。"""
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")  # 用文件占住路径，makedirs 必失败
    monkeypatch.setattr(history, "REPORTS_DIR", str(blocker))
    assert history.save_session({"turns": []}) == ""


def test_load_sessions_skips_broken_files(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    (sessions_dir / "session_a.json").write_text("{ 不是合法 json", encoding="utf-8")
    (sessions_dir / "session_b.json").write_text('{"turns": []}', encoding="utf-8")
    out = history.load_sessions()
    assert len(out) == 1 and out[0]["file"] == "session_b.json"


def test_decision_stats_counts_actions():
    turns = [
        {"action": "followup"},
        {"action": "followup"},
        {"action": "switch_topic"},
    ]
    stats = eval_session.decision_stats(turns)
    assert stats["followup"] == 2
    assert stats["switch_topic"] == 1
    assert stats.get("end", 0) == 0


def test_history_before_builds_context():
    turns = [
        {"question": "q1", "answer": "a1"},
        {"question": "q2", "answer": "a2"},
    ]
    text = eval_session._history_before(turns, 1)
    assert "q1" in text and "a1" in text
    assert "q2" not in text
    assert "开场" in eval_session._history_before(turns, 0)


def test_write_report_flags_zero_followups(tmp_path):
    """零追问必须在报告里被明确标出 —— 这正是历史事故的信号。"""
    session = {
        "file": "session_x.json",
        "time": "2026-10-11 20:00",
        "stamp": "x",
        "turns": [
            {"round": 1, "action": "switch_topic", "topic": "T", "question": "Q1", "answer": "A1"},
        ],
    }
    verdict = judge.JudgeVerdict(
        relevance=5, specificity=4, depth=4, evidence="Q1", reason="ok"
    )
    out = eval_session.write_report(
        session, [(session["turns"][0], verdict, True)], out_path=str(tmp_path / "r.md")
    )
    text = open(out, encoding="utf-8").read()
    assert "一次追问都没有" in text
    assert "决策分布" in text and "提问质量" in text and "Q1" in text
    assert "证据可回查：1/1" in text


def test_write_report_notes_healthy_followups(tmp_path):
    session = {
        "file": "session_y.json",
        "time": "2026-10-11 20:00",
        "stamp": "y",
        "turns": [
            {"round": 1, "action": "followup", "topic": "T", "question": "Q1", "answer": "A1"},
            {"round": 2, "action": "switch_topic", "topic": "T2", "question": "Q2", "answer": "A2"},
        ],
    }
    verdict = judge.JudgeVerdict(
        relevance=4, specificity=4, depth=3, evidence="Q1", reason="ok"
    )
    out = eval_session.write_report(
        session,
        [(session["turns"][0], verdict, True), (session["turns"][1], verdict, False)],
        out_path=str(tmp_path / "r2.md"),
    )
    text = open(out, encoding="utf-8").read()
    assert "一次追问都没有" not in text
    assert "追问占比 50.0%" in text
    # 编造引文的那条必须在报告里被标出来，不能和可回查的混在一起
    assert "证据可回查：1/2" in text
    assert "❗未在原文找到" in text


if __name__ == "__main__":
    test_build_turns_pairs_answers()
    test_build_turns_skips_leading_unpaired_message()
    test_build_turns_without_answers_yet()
    test_decision_stats_counts_actions()
    test_history_before_builds_context()
    print("\nSession unit tests passed")
