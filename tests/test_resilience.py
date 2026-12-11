"""超时控制、三态熔断器（closed -> open -> half_open -> closed）与优雅降级测试。"""
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import api


def _parse_sse(resp) -> list[dict]:
    events = []
    for line in resp.iter_lines():
        if line and line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


@pytest.fixture(autouse=True)
def reset_api_state():
    api._rate_limiter.reset()
    api._llm_breaker.reset()
    yield
    api._rate_limiter.reset()
    api._llm_breaker.reset()


def test_retrieval_timeout_returns_504(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_TIMEOUT_SEC", "0.05")
    monkeypatch.setattr(api, "get_pipeline", lambda tid="default": ("s", "b", "r", "llm"))

    def slow_retrieve(*args, **kwargs):
        time.sleep(0.25)
        return False, []

    monkeypatch.setattr(api.app, "retrieve_or_refuse", slow_retrieve)

    client = TestClient(api.fastapi_app)
    resp = client.post("/chat", json={"question": "测试检索超时"})
    assert resp.status_code == 504
    assert "检索超时" in resp.json()["detail"]


def test_circuit_breaker_trips_open_fast_fails_and_recovers_half_open(monkeypatch):
    monkeypatch.setenv("CB_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("CB_RECOVERY_SEC", "10")

    now = [100.0]
    breaker = api._CircuitBreaker(clock=lambda: now[0])
    monkeypatch.setattr(api, "_llm_breaker", breaker)

    should_fail = [True]

    class FlakyLLM:
        def stream(self, messages, **kwargs):
            if should_fail[0]:
                raise RuntimeError("upstream 502 Bad Gateway")
            yield SimpleNamespace(content="恢复正常回答[1]")

    fake_docs = [Document(page_content="参考片段")]
    monkeypatch.setattr(api, "get_pipeline", lambda tid="default": ("s", "b", "r", FlakyLLM()))
    monkeypatch.setattr(api.app, "retrieve_or_refuse", lambda *a, **kw: (False, fake_docs))

    client = TestClient(api.fastapi_app)

    # 连续两次上游异常 -> 熔断器从 closed 跳到 open
    e1 = _parse_sse(client.post("/chat", json={"question": "q1"}))
    assert e1[-1]["code"] == "upstream_error"
    assert breaker.state == "closed"

    e2 = _parse_sse(client.post("/chat", json={"question": "q2"}))
    assert e2[-1]["code"] == "upstream_error"
    assert breaker.state == "open"
    assert client.get("/health").json()["llm_circuit"] == "open"

    # 冷却期内第 3 次请求：毫秒级快速失败返回 503 + Retry-After，不再打上游
    r_open = client.post("/chat", json={"question": "q3"})
    assert r_open.status_code == 503
    assert "熔断保护中" in r_open.json()["detail"]
    assert r_open.headers.get("retry-after") == "10"

    # 时钟推进超过 10s 冷却期，且上游已恢复 -> 进入 half_open 探测成功 -> 回到 closed
    now[0] += 11.0
    should_fail[0] = False
    r_recover = client.post("/chat", json={"question": "q4"})
    assert r_recover.status_code == 200
    events = _parse_sse(r_recover)
    assert any(ev.get("chunk") == "恢复正常回答[1]" for ev in events)
    assert events[-1] == {"done": True}
    assert breaker.state == "closed"
    assert client.get("/health").json()["llm_circuit"] == "closed"


def test_refusal_still_works_when_llm_circuit_is_open(monkeypatch):
    """优雅降级：即使上游 LLM 处于 open 熔断态，本地向量门限拒答请求仍正常返回 200。"""
    monkeypatch.setenv("CB_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("CB_RECOVERY_SEC", "60")
    api._llm_breaker.record_failure(threshold=1)
    assert api._llm_breaker.state == "open"

    monkeypatch.setattr(api, "get_pipeline", lambda tid="default": ("s", "b", "r", object()))
    monkeypatch.setattr(api.app, "retrieve_or_refuse", lambda *a, **kw: (True, []))

    client = TestClient(api.fastapi_app)
    resp = client.post("/chat", json={"question": "无关闲聊问题"})
    assert resp.status_code == 200
    events = _parse_sse(resp)
    assert events == [{"answer": api.app.REFUSAL, "refused": True}]


def test_llm_stream_timeout_trips_breaker_and_emits_timeout_code(monkeypatch):
    monkeypatch.setenv("LLM_STREAM_TIMEOUT_SEC", "0.05")
    monkeypatch.setenv("CB_FAILURE_THRESHOLD", "1")

    class HangingLLM:
        def stream(self, messages, **kwargs):
            yield SimpleNamespace(content="首字")
            time.sleep(0.25)
            yield SimpleNamespace(content="永远到不了")

    fake_docs = [Document(page_content="资料")]
    monkeypatch.setattr(api, "get_pipeline", lambda tid="default": ("s", "b", "r", HangingLLM()))
    monkeypatch.setattr(api.app, "retrieve_or_refuse", lambda *a, **kw: (False, fake_docs))

    client = TestClient(api.fastapi_app)
    resp = client.post("/chat", json={"question": "流式超时测试"})
    assert resp.status_code == 200
    events = _parse_sse(resp)
    assert events[0] == {"chunk": "首字"}
    assert events[-1]["code"] == "timeout"
    assert api._llm_breaker.state == "open"
