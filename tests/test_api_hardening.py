"""FastAPI 生产加固测试：/health、API Key 鉴权、文件大小限制、滑动窗口限流。

无任何 live LLM / Embedding 调用，毫秒级完成。
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from fastapi.testclient import TestClient

import api


def _client():
    api._rate_limiter.reset()
    return TestClient(api.fastapi_app)


def test_health_endpoint():
    resp = _client().get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "pipeline_ready" in data


def test_api_key_enforced_when_configured(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "secret-token-123")
    monkeypatch.setattr(api.app, "DATA_DIR", str(tmp_path))
    client = _client()

    # /health 免鉴权
    assert client.get("/health").status_code == 200

    # 缺失或错误 API Key -> 401
    r_missing = client.post("/chat", json={"question": "hi"})
    assert r_missing.status_code == 401

    r_wrong = client.post(
        "/upload",
        headers={"X-API-Key": "wrong"},
        files={"file": ("a.txt", b"hello")},
    )
    assert r_wrong.status_code == 401

    # 正确 API Key -> 通过鉴权（进入参数校验返回 400 而非 401）
    r_ok = client.post(
        "/upload",
        headers={"X-API-Key": "secret-token-123"},
        files={"file": ("empty.txt", b"   ")},
    )
    assert r_ok.status_code == 400


def test_upload_rejects_oversized_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "16")
    monkeypatch.setattr(api.app, "DATA_DIR", str(tmp_path))
    client = _client()

    resp = client.post(
        "/upload",
        files={"file": ("big.txt", b"x" * 32)},
    )
    assert resp.status_code == 413
    assert "超过限制" in resp.json()["detail"]
    assert list(tmp_path.iterdir()) == [], "超限文件不该落盘"


def test_rate_limit_returns_429(monkeypatch, tmp_path):
    monkeypatch.setenv("RATE_LIMIT_RPM", "2")
    monkeypatch.setattr(api.app, "DATA_DIR", str(tmp_path))
    client = _client()

    # 前两次进入业务逻辑（空文件返回 400）
    assert client.post("/upload", files={"file": ("a.txt", b" ")}).status_code == 400
    assert client.post("/upload", files={"file": ("b.txt", b" ")}).status_code == 400

    # 第 3 次触发限流 -> 429
    r3 = client.post("/upload", files={"file": ("c.txt", b" ")})
    assert r3.status_code == 429
    assert r3.headers.get("retry-after") == "60"
