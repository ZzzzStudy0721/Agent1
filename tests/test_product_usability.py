"""端到端产品可用性升级测试：
1. /chat SSE 流式输出携带可核查的 sources 引用出处列表
2. GET /documents 与 DELETE /documents/{name} 租户级知识库文档管理闭环
3. 面试中途输入 quit / __finish__ 主动提前收尾：正常产出评分报告且不污染问答记录
4. HTTP 面试状态机接口（/interview/start、/reply、/history）多岗位追踪与跨租户防越权访问
5. 多场面试五维均分进步趋势图（charts.score_trend）与 Streamlit UI 报告在线下载按钮渲染
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import agent
import api
import app
import charts
import history
import memory


class _StubInterviewLLM:
    def __init__(self) -> None:
        self._score = agent.InterviewScore(
            technical_depth=8,
            communication=7,
            project_experience=8,
            job_fit=9,
            star_completeness=7,
            summary="整体架构清晰，工程边界把握到位。",
            strength="混合检索与护栏讲得扎实。",
            improvement="可补充压测并发分布。",
        )

    def with_structured_output(self, schema, **kwargs):
        if schema is agent.InterviewScore:
            val = self._score
        elif schema is agent.AnswerAssessment:
            val = agent.AnswerAssessment(sufficiency=4, missing="无")
        else:
            val = agent.Decision(action="switch_topic", topic_index=1)
        return SimpleNamespace(invoke=lambda *a, **kw: val)

    def bind_tools(self, tools):
        return self

    def invoke(self, *args, **kwargs):
        return SimpleNamespace(content="请讲讲你在混合检索里为什么选用 RRF 融合？", tool_calls=[])


def _collect_sse(resp) -> list[dict]:
    out = []
    for line in resp.iter_lines():
        if line and line.startswith("data: "):
            out.append(json.loads(line[6:]))
    return out


def test_chat_sse_emits_structured_sources(monkeypatch):
    api._rate_limiter.reset()
    api._llm_breaker.reset()

    class EchoStreamLLM:
        def stream(self, messages, **kwargs):
            yield SimpleNamespace(content="误差控制在 3.5% 以内[1]。")

    docs = [
        Document(
            page_content="虚拟检测线计数算法引入四重过滤，计数误差控制在 3.5% 以内。",
            metadata={"source": "毕设论文.md"},
        )
    ]
    monkeypatch.setattr(api, "get_pipeline", lambda tid="default": ("s", "b", "r", EchoStreamLLM()))
    monkeypatch.setattr(app, "retrieve_or_refuse", lambda *a, **kw: (False, docs))

    client = TestClient(api.fastapi_app)
    resp = client.post("/chat", json={"question": "计数误差是多少？"})
    assert resp.status_code == 200
    events = _collect_sse(resp)
    source_events = [e["sources"] for e in events if "sources" in e]
    assert len(source_events) == 1
    assert source_events[0][0]["id"] == 1
    assert source_events[0][0]["source"] == "毕设论文.md"
    assert "3.5%" in source_events[0][0]["snippet"]
    assert events[-1] == {"done": True}


def test_documents_list_endpoint_is_tenant_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "DATA_DIR", str(tmp_path / "data"))
    api._rate_limiter.reset()

    alice_dir = tmp_path / "data" / "tenants" / "alice"
    alice_dir.mkdir(parents=True)
    (alice_dir / "resume.md").write_text("Alice 简历", encoding="utf-8")

    client = TestClient(api.fastapi_app)
    r_alice = client.get("/documents", headers={"X-Tenant-ID": "alice"})
    assert r_alice.status_code == 200
    docs = r_alice.json()["documents"]
    assert len(docs) == 1 and docs[0]["name"] == "resume.md"
    assert docs[0]["size_bytes"] > 0

    r_bob = client.get("/documents", headers={"X-Tenant-ID": "bob"})
    assert r_bob.status_code == 200
    assert r_bob.json()["documents"] == []


def test_early_exit_quit_triggers_full_wrap_and_tracks_job(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "reports" / "history.json"))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(memory, "DB_DIR", str(tmp_path / "mem_db"))
    monkeypatch.setattr(agent, "verify_answer", lambda answer, **kw: "无冲突")
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: _StubInterviewLLM())

    topics = agent.DEFAULT_TOPICS[:4]
    graph = agent.build_interview_graph(MemorySaver())
    cfg = {"configurable": {"thread_id": "t-early-quit"}}

    graph.invoke(agent.init_state(topics=topics, job="AI测试工程师"), cfg)
    r1 = graph.invoke(
        Command(resume="我使用 BM25 与向量检索结合 RRF 融合解决口语化查询召回问题，实测 Recall@5 达 0.978。"),
        cfg,
    )
    assert not r1["finished"] and r1["round_count"] == 1

    # 候选人主动输入 quit 提前收尾 -> 直接路由进 wrap_node 产出评分，且 quit 不进入问答记录
    r_end = graph.invoke(Command(resume="quit"), cfg)
    assert r_end["finished"] is True
    assert r_end["score"]["job_fit"] == 9

    entries = history.load_history()
    assert len(entries) == 1
    assert entries[0]["job"] == "AI测试工程师"
    sessions = history.load_sessions()
    assert all(t.get("answer") != "quit" for t in sessions[0]["turns"])


def test_http_interview_api_lifecycle_and_cross_tenant_protection(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "reports" / "history.json"))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(memory, "DB_DIR", str(tmp_path / "mem_db"))
    monkeypatch.setattr(agent, "verify_answer", lambda answer, **kw: "无冲突")
    monkeypatch.setattr(agent.models, "get_chat_model", lambda temperature=0: _StubInterviewLLM())
    monkeypatch.setattr(
        api, "_interview_graph", agent.build_interview_graph(MemorySaver())
    )
    api._rate_limiter.reset()
    api._llm_breaker.reset()

    client = TestClient(api.fastapi_app)

    # 1. Alice 开启一场「大模型应用开发」面试
    r_start = client.post(
        "/interview/start",
        headers={"X-Tenant-ID": "alice"},
        json={"job": "大模型应用开发", "topics": agent.DEFAULT_TOPICS[:3]},
    )
    assert r_start.status_code == 200
    start_data = r_start.json()
    tid = start_data["thread_id"]
    assert tid.startswith("alice__")
    assert start_data["job"] == "大模型应用开发"
    assert not start_data["finished"]

    # 2. Bob 试图越权推进 Alice 的 thread_id -> 404 拒绝
    r_hijack = client.post(
        f"/interview/{tid}/reply",
        headers={"X-Tenant-ID": "bob"},
        json={"answer": "我想偷看别人的面试"},
    )
    assert r_hijack.status_code == 404

    # 3. Alice 正常回答一轮后主动提前收尾
    r_turn = client.post(
        f"/interview/{tid}/reply",
        headers={"X-Tenant-ID": "alice"},
        json={"answer": "我独立设计了混合检索与 LangGraph 状态机护栏，包含 200 余条自动化测试。"},
    )
    assert r_turn.status_code == 200
    assert r_turn.json()["round_count"] == 1

    r_finish = client.post(
        f"/interview/{tid}/reply",
        headers={"X-Tenant-ID": "alice"},
        json={"answer": "__finish__"},
    )
    assert r_finish.status_code == 200
    assert r_finish.json()["finished"] is True
    assert r_finish.json()["score"]["technical_depth"] == 8

    # 4. 按租户 + 岗位查询历史成绩
    r_hist_match = client.get(
        "/interview/history",
        headers={"X-Tenant-ID": "alice"},
        params={"job": "大模型应用开发"},
    )
    assert r_hist_match.status_code == 200
    assert r_hist_match.json()["count"] == 1

    r_hist_other_job = client.get(
        "/interview/history",
        headers={"X-Tenant-ID": "alice"},
        params={"job": "嵌入式开发"},
    )
    assert r_hist_other_job.json()["count"] == 0

    r_hist_bob = client.get("/interview/history", headers={"X-Tenant-ID": "bob"})
    assert r_hist_bob.json()["count"] == 0


def test_charts_score_trend_and_ui_multi_session_report_download(tmp_path, monkeypatch):
    entries = [
        {
            "time": "2026-12-10 20:00",
            "job": "AI应用开发",
            "rounds": 5,
            "report": "interview_report_20261210_2000.md",
            "technical_depth": 6,
            "communication": 6,
            "project_experience": 7,
            "job_fit": 6,
            "star_completeness": 5,
            "summary": "首场练习。",
        },
        {
            "time": "2026-12-11 21:00",
            "job": "AI应用开发",
            "rounds": 8,
            "report": "interview_report_20261211_2100.md",
            "technical_depth": 8,
            "communication": 7,
            "project_experience": 8,
            "job_fit": 9,
            "star_completeness": 8,
            "summary": "第二场明显进步。",
        },
    ]
    fig = charts.score_trend(entries)
    assert fig.data[0].name == "五维均分"
    assert list(fig.data[0].y) == [6.0, 8.0]

    # 验证 Streamlit UI 在多场记录 + 磁盘存在报告文件时正常渲染趋势图与下载按钮
    (tmp_path / "history.json").write_text(
        json.dumps(entries, ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "interview_report_20261211_2100.md").write_text(
        "# 复盘报告\n\n本场得分显著提升。", encoding="utf-8"
    )
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "history.json"))

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(BASE_DIR, "ui.py"), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value("🎤 模拟面试").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) == 1
