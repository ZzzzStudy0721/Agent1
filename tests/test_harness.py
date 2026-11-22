"""Loop-graph (LangGraph Harness) tests: interrupt-driven interview loop with a
stubbed LLM — no live API calls, no live marker needed.

Covers: greeting + interrupt on first run, resume runs one interviewer turn,
an end decision wraps the interview, and a finished thread gets the closing
note instead of a fresh greeting.
"""
import os
import re
import sys
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

import agent  # noqa: E402
import history  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402
import pytest  # noqa: E402

TOPICS = ["话题A：说明A", "话题B：说明B", "话题C：说明C"]

# 回答充分性硬规则（agent._needs_followup）会把短于 20 字、或含回避话术的
# 回答直接判为 followup，不再走脚本化的 LLM 决策。这里用够长、有实质内容的
# 回答，才能让这些测试继续验证它们本来要验证的东西（wrap / 评分 / 落盘）。
ANSWER_LONG = (
    "我毕设做的是基于 YOLOv8n 和 DeepSORT 的交通视频车辆检测与计数系统，"
    "检测精度 mAP@0.5 达到 93.2%，ID 切换比 SORT 降低 46.7%。"
)
ANSWER_LONG_2 = (
    "车辆计数采用虚拟检测线算法，配合最小尺寸过滤、有效区域掩码和 Track ID 去重，"
    "计数误差控制在 3.5% 以内。"
)
ANSWER_LONG_3 = "系统用 PyQt5 做界面、Flask 提供接口，模型通过 ONNX 导出后加速推理。"


class FakeLLM:
    """Stub chat model: structured output returns a scripted Decision — or a
    scripted InterviewScore when wrap asks for the review scores — plain invoke
    returns fixed text, tool calling returns no tool calls."""

    def __init__(self, decision=None, text="追问：请补充量化数据。", score=None):
        self._decision = decision or agent.Decision(action="followup")
        self._text = text
        # every structured call's `method` kwarg, for the regression test below
        self.methods: list = []
        self._score = score or agent.InterviewScore(
            technical_depth=7,
            communication=6,
            project_experience=8,
            job_fit=7,
            star_completeness=5,
            summary="整体表现稳健，项目细节讲得清楚。",
            strength="项目经历描述具体。",
            improvement="缺少量化数据。",
        )

    def with_structured_output(self, schema, **kwargs):
        self.methods.append(kwargs.get("method"))
        return _Structured(self._pick(schema))

    def _pick(self, schema):
        if schema is agent.InterviewScore:
            return self._score
        if schema is agent.AnswerAssessment:
            # 3 分落在模糊区间，decision_node 会继续走原来的决策调用，
            # 让这些测试保持验证「决策 → 提问 → 落盘」这条主线。
            return agent.AnswerAssessment(sufficiency=3, missing="无")
        return self._decision

    def invoke(self, *args, **kwargs):
        return SimpleNamespace(content=self._text, tool_calls=[])

    def bind_tools(self, tools):
        return self


class _Structured:
    def __init__(self, decision):
        self._decision = decision

    def invoke(self, *args, **kwargs):
        return self._decision


class _ExportingLLM(FakeLLM):
    """FakeLLM that answers the report-export call with a real tool call.

    By default it echoes back the filename the prompt asked for; pass
    `filename` to make it disobey, the way a real model sometimes does.
    """

    def __init__(self, *args, filename=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._filename = filename

    def invoke(self, prompt, *args, **kwargs):
        match = re.search(r'保存为 (\S+\.md)', prompt) if isinstance(prompt, str) else None
        name = self._filename or (match.group(1) if match else None)
        if not name:
            return super().invoke(prompt, *args, **kwargs)
        return SimpleNamespace(
            content="",
            tool_calls=[
                {
                    "name": "export_report",
                    "args": {"filename": name, "content": "# 复盘报告"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        )


@pytest.fixture
def loop_graph(monkeypatch):
    """Loop graph with topic extraction and the chat model stubbed out."""
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    monkeypatch.setattr(
        agent.models, "get_chat_model", lambda temperature=0: FakeLLM()
    )
    return agent.build_interview_graph(MemorySaver())


def _start(graph, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(agent.init_state(), config)
    return config, result


def test_first_run_greets_and_interrupts(loop_graph):
    config, result = _start(loop_graph, "t-greet")
    assert "__interrupt__" in result, "first run must pause for the answer"
    assert result["topics"] == TOPICS
    assert result["messages"][-1].type == "ai"
    assert result["messages"][-1].content == agent.GREETING


def test_resume_runs_one_interviewer_turn(loop_graph):
    config, _ = _start(loop_graph, "t-turn")
    result = loop_graph.invoke(Command(resume=ANSWER_LONG), config)
    assert "__interrupt__" in result, "open interview keeps waiting for answers"
    assert not result["finished"]
    assert result["round_count"] == 1
    assert result["messages"][-2].type == "human"
    assert result["messages"][-2].content == ANSWER_LONG
    assert result["messages"][-1].type == "ai"
    assert result["messages"][-1].content == "追问：请补充量化数据。"


def test_sparse_input_run(loop_graph):
    """A Harness run may start with an empty input dict: the graph fills every
    missing field itself instead of raising KeyError (regression)."""
    config = {"configurable": {"thread_id": "t-sparse"}}
    result = loop_graph.invoke({}, config)
    assert "__interrupt__" in result, "first run must pause for the answer"
    assert result["topics"] == TOPICS
    assert result["finished"] is False
    assert result["round_count"] == 0
    assert result["messages"][-1].content == agent.GREETING


def test_message_dict_from_harness(loop_graph):
    """Messages arriving as plain dicts (what the Harness UI sends) are
    normalized, and a run that already carries the candidate's message answers
    it directly instead of greeting into the void."""
    config = {"configurable": {"thread_id": "t-dict"}}
    result = loop_graph.invoke(
        {"messages": [{"role": "user", "content": "我是应届生。"}]}, config
    )
    assert "__interrupt__" in result
    assert result["round_count"] == 1, "the candidate's message must be answered"
    assert result["messages"][0].type == "human"
    assert result["messages"][0].content == "我是应届生。"
    assert result["messages"][-1].type == "ai"


def test_end_decision_wraps_interview(monkeypatch):
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    monkeypatch.setattr(
        agent.models,
        "get_chat_model",
        lambda temperature=0: FakeLLM(
            decision=agent.Decision(action="end"), text="总结：表现不错。"
        ),
    )
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-wrap")
    result = graph.invoke(Command(resume=ANSWER_LONG), config)
    assert "__interrupt__" not in result, "wrap must end the graph"
    assert result["finished"]
    assert result["messages"][-1].type == "ai"
    assert "面试结束" in result["messages"][-1].content


def test_wrap_records_structured_score(monkeypatch):
    """The review must write a chartable score dict, not just prose."""
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    monkeypatch.setattr(
        agent.models,
        "get_chat_model",
        lambda temperature=0: FakeLLM(
            decision=agent.Decision(action="end"), text="总结：表现不错。"
        ),
    )
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-score")
    result = graph.invoke(Command(resume=ANSWER_LONG), config)

    assert result["score"]["technical_depth"] == 7
    assert result["score"]["star_completeness"] == 5
    assert set(result["score"]) >= {key for key, _ in agent.SCORE_DIMENSIONS}
    content = result["messages"][-1].content
    assert "本场评分" in content, "scores must show up in the chat transcript"


def test_scoring_failure_falls_back_to_text(monkeypatch, tmp_path):
    """A broken scoring call must not block the interview from wrapping up."""
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "history.json"))
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    llm = FakeLLM(decision=agent.Decision(action="end"), text="总结：表现不错。")

    def boom(schema, **kwargs):
        if schema is agent.InterviewScore:
            raise RuntimeError("scoring backend down")
        if schema is agent.AnswerAssessment:
            return _Structured(agent.AnswerAssessment(sufficiency=3, missing="无"))
        return _Structured(llm._decision)

    monkeypatch.setattr(llm, "with_structured_output", boom)
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-score-fail")
    result = graph.invoke(Command(resume=ANSWER_LONG), config)

    assert result["finished"], "wrap must still finish"
    assert result["score"] == {}
    assert "总结：表现不错。" in result["messages"][-1].content
    assert history.load_history() == [], "a scoreless run must not enter the history table"


def test_wrap_records_history_entry(monkeypatch, tmp_path):
    """Wrapping up must leave a history entry behind — that file is what the
    history table (and later the radar / trend charts) reads."""
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "history.json"))
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    llm = FakeLLM(decision=agent.Decision(action="followup"))
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-history")
    graph.invoke(Command(resume=ANSWER_LONG), config)  # one interviewer turn
    llm._decision = agent.Decision(action="end")  # then wrap up
    graph.invoke(Command(resume=ANSWER_LONG_2), config)

    entries = history.load_history()
    assert len(entries) == 1, "exactly one entry per finished interview"
    entry = entries[0]
    assert entry["technical_depth"] == 7
    assert entry["rounds"] == 1, "the round count comes from the finished state"
    assert entry["topics"] == TOPICS
    assert entry["job"] == history.DEFAULT_JOB
    assert entry["time"], "the table sorts and labels rows by time"


def test_report_filename_carries_a_timestamp(monkeypatch, tmp_path):
    """Each run must export its own report file: with a fixed name every
    history entry would point at whichever interview ran last."""
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "history.json"))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    monkeypatch.setattr(
        agent.models,
        "get_chat_model",
        lambda temperature=0: _ExportingLLM(decision=agent.Decision(action="end")),
    )
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-report")
    graph.invoke(Command(resume=ANSWER_LONG), config)

    report = history.load_history()[0]["report"]
    assert re.fullmatch(r"interview_report_\d{8}_\d{4}\.md", report), report
    assert os.path.isfile(os.path.join(str(tmp_path), report)), "the entry must point at a real file"


def test_report_filename_is_imposed_on_the_model(monkeypatch, tmp_path):
    """A model that exports under a filename of its own choosing must not break
    the link between a history entry and its report file. The prompt asks for a
    timestamped name, but a real model sometimes ignores that."""
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "history.json"))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    monkeypatch.setattr(
        agent.models,
        "get_chat_model",
        lambda temperature=0: _ExportingLLM(
            decision=agent.Decision(action="end"), filename="随手起的名字.md"
        ),
    )
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-report-name")
    graph.invoke(Command(resume=ANSWER_LONG), config)

    report = history.load_history()[0]["report"]
    assert re.fullmatch(r"interview_report_\d{8}_\d{4}\.md", report), report
    assert os.path.isfile(os.path.join(str(tmp_path), report))
    assert not os.path.isfile(os.path.join(str(tmp_path), "随手起的名字.md"))


def test_structured_calls_pin_function_calling(monkeypatch):
    """Regression: DeepSeek's OpenAI-compatible endpoint ignores the json_schema
    response format that `with_structured_output` picks by default — it answers
    in prose, pydantic fails, and decision routing silently degrades to
    `switch_topic` (no follow-ups at all). Every structured call must pin the
    method explicitly; this test fails if a new call site forgets."""
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    llm = FakeLLM(decision=agent.Decision(action="end"), text="总结：表现不错。")
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-method")
    graph.invoke(Command(resume=ANSWER_LONG), config)

    assert llm.methods, "no structured call reached the model"
    assert set(llm.methods) == {agent.models.STRUCTURED_METHOD}


def test_finished_thread_gets_closing_note(monkeypatch):
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    monkeypatch.setattr(
        agent.models,
        "get_chat_model",
        lambda temperature=0: FakeLLM(decision=agent.Decision(action="end")),
    )
    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-farewell")
    result = graph.invoke(Command(resume=ANSWER_LONG), config)
    assert result["finished"]
    # a new message on the finished thread reruns the graph: prepare sees
    # finished=True and answers with the closing note instead of a greeting
    result2 = graph.invoke({"messages": [HumanMessage(content="再问一下？")]}, config)
    assert "__interrupt__" not in result2
    assert result2["messages"][-1].content == agent.FINISHED_NOTE


class _ScriptedDecisionLLM(FakeLLM):
    """按顺序返回预设决策的 FakeLLM：用来跑一场有多个动作的面试。"""

    def __init__(self, decisions, **kwargs):
        super().__init__(**kwargs)
        self._decisions = list(decisions)
        self._i = 0

    def with_structured_output(self, schema, **kwargs):
        self.methods.append(kwargs.get("method"))
        return _Structured(self._pick(schema))

    def _pick(self, schema):
        if schema is agent.AnswerAssessment:
            return agent.AnswerAssessment(sufficiency=3, missing="无")
        if schema is agent.InterviewScore:
            return self._score
        d = self._decisions[min(self._i, len(self._decisions) - 1)]
        self._i += 1
        return d


def test_session_dump_records_every_turn(monkeypatch, tmp_path):
    """整场跑完后，会话明细要落盘：每轮的决策、话题、提问、回答都要在。

    这是离线评估（追问占比、逐轮提问打分）唯一的数据来源，也是
    「跑一场真实面试」与「留下可分析的数据」之间的那一步。"""
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    llm = _ScriptedDecisionLLM([
        agent.Decision(action="switch_topic", topic_index=1),
        agent.Decision(action="followup"),
        agent.Decision(action="end"),
    ])
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)

    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-session-dump")
    graph.invoke(Command(resume=ANSWER_LONG), config)
    graph.invoke(Command(resume=ANSWER_LONG_2), config)
    result = graph.invoke(Command(resume=ANSWER_LONG_3), config)

    assert result["finished"]
    sessions = history.load_sessions()
    assert len(sessions) == 1
    turns = sessions[0]["turns"]
    # 两个提问轮各一条记录；结束那轮没有提问，也不该混进来
    assert [t["action"] for t in turns] == ["switch_topic", "followup"]
    assert [t["question"] for t in turns] == ["追问：请补充量化数据。"] * 2
    assert turns[0]["topic"] == TOPICS[0]
    # 回答配的是问题之后收到的输入：第 1 个问题是在听完开场回答后才生成的，
    # 所以它的回答是第二条输入，而不是开场那条。
    assert turns[0]["answer"] == ANSWER_LONG_2
    assert turns[1]["answer"] == ANSWER_LONG_3


def _msg(kind: str, content: str):
    return SimpleNamespace(type=kind, content=content)


def test_build_turns_pairs_each_question_with_the_answer_that_follows():
    """回归：开场问候占掉一个 ai 槽位，问题必须配它之后的回答。

    错位一轮的典型症状是面试官「引用」候选人还没说过的内容——
    实际上是落盘把上一轮的回答配给了下一轮的问题。
    """
    messages = [
        _msg("ai", agent.GREETING),
        _msg("human", "开场自我介绍"),
        _msg("ai", "问题1"),
        _msg("human", "回答1"),
        _msg("ai", "问题2"),
        _msg("human", "回答2"),
    ]
    turns = [{"round": 1, "question": "问题1"}, {"round": 2, "question": "问题2"}]

    out = agent._build_turns({"messages": messages, "turns": turns})  # type: ignore[arg-type]

    assert [t["answer"] for t in out] == ["回答1", "回答2"]


def test_build_turns_without_greeting_keeps_pairing():
    """Harness 直接发消息开跑（没有问候语）时，配对不应被跳过逻辑影响。"""
    messages = [
        _msg("human", "直接开跑"),
        _msg("ai", "问题1"),
        _msg("human", "回答1"),
    ]
    turns = [{"round": 1, "question": "问题1"}]

    out = agent._build_turns({"messages": messages, "turns": turns})  # type: ignore[arg-type]

    assert out[0]["answer"] == "回答1"


def test_turns_accumulate_across_rounds(monkeypatch, tmp_path):
    """turns 是累加字段：每轮的决策都要保留，不能被下一轮覆盖。"""
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(agent, "prepare_topics", lambda n=8: TOPICS)
    monkeypatch.setattr(agent, "verify_answer", lambda answer: "无冲突")
    llm = _ScriptedDecisionLLM([
        agent.Decision(action="switch_topic", topic_index=1),
        agent.Decision(action="switch_topic", topic_index=2),
    ])
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: llm)

    graph = agent.build_interview_graph(MemorySaver())
    config, _ = _start(graph, "t-turns-accumulate")
    result = graph.invoke(Command(resume=ANSWER_LONG), config)
    result = graph.invoke(Command(resume=ANSWER_LONG_2), config)

    assert [t["topic"] for t in result["turns"]] == [TOPICS[0], TOPICS[1]]
    assert [t["round"] for t in result["turns"]] == [1, 2]
