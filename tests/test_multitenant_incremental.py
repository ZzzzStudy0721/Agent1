"""P1 多租户隔离与增量索引测试：
1. X-Tenant-ID 校验与路径穿越防护
2. BM25 空库安全启动与按文档增量 upsert
3. Chroma 单文档增量 upsert（内容未变零重算 embedding、修改单文件不重算其他文件）
4. sync_directory 清理已删文件且不销毁已有 Chroma collection 句柄
5. FastAPI 多租户（alice vs bob）物理存储隔离、检索零串扰、幂等上传与单文档删除
"""
import hashlib
import json
import math
import os
import sys
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

import api
import app
import retrieval


class CountingKeywordEmbeddings(Embeddings):
    """确定性轻量测试 Embedding：按关键字桶生成归一化向量，并统计 embed_documents 调用次数。"""

    KEYWORDS = ["alice", "9988", "bob", "7766", "版本1", "版本2", "通用"]

    def __init__(self) -> None:
        self.embed_doc_calls = 0
        self.embedded_texts: list[str] = []

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        raw = [1.0 if kw in low else 0.0 for kw in self.KEYWORDS]
        # 附加确定性哈希微扰防止全零向量导致余弦相似度 NaN
        digest = hashlib.sha256(low.encode("utf-8")).digest()
        raw.extend((b / 255.0) * 0.05 for b in digest[:9])
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_doc_calls += 1
        self.embedded_texts.extend(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class DummyReranker:
    def rerank_with_scores(self, query: str, chunks: list) -> list:
        return [(c, 1.0 - idx * 0.01) for idx, c in enumerate(chunks)]


class DummyEchoLLM:
    """把检索到的参考资料原样流式回显，便于精确断言租户检索隔离结果。"""

    def stream(self, messages, **kwargs):
        human_msg = messages[-1][1]
        yield SimpleNamespace(content=human_msg)


def _read_sse(resp) -> tuple[str, bool]:
    chunks = []
    for line in resp.iter_lines():
        if not line or not line.startswith("data: "):
            continue
        payload = json.loads(line[6:])
        if "answer" in payload:
            return payload["answer"], payload.get("refused", False)
        if "chunk" in payload:
            chunks.append(payload["chunk"])
    return "".join(chunks), False


def test_tenant_id_validation_blocks_path_traversal():
    assert app.validate_tenant_id(None) == "default"
    assert app.validate_tenant_id("   ") == "default"
    assert app.validate_tenant_id("user_Alice-01") == "user_Alice-01"

    for bad in ["../etc", "a/b", "a\\b", "bad space", "中文租户", "x" * 65]:
        with pytest.raises(ValueError, match="非法 tenant_id"):
            app.validate_tenant_id(bad)

    api._rate_limiter.reset()
    client = TestClient(api.fastapi_app)
    r = client.post(
        "/chat",
        headers={"X-Tenant-ID": "../../passwd"},
        json={"question": "hello"},
    )
    assert r.status_code == 400
    assert "非法 tenant_id" in r.json()["detail"]


def test_bm25_empty_and_incremental_upsert():
    bm25 = retrieval.BM25Index([])
    assert bm25.search("任意查询") == []

    chunks_a, _, _ = app.chunk_document("Python 异步编程指南", source="a.md")
    chunks_b, _, _ = app.chunk_document("Docker 容器化部署实践", source="b.md")
    bm25.upsert("a.md", chunks_a)
    bm25.upsert("b.md", chunks_b)
    assert len(bm25.chunks) == len(chunks_a) + len(chunks_b)

    # 更新 a.md 不影响 b.md
    chunks_a2, _, _ = app.chunk_document("Kubernetes 集群运维手册", source="a.md")
    bm25.upsert("a.md", chunks_a2)
    sources = [c.metadata["source"] for c in bm25.chunks]
    assert sources.count("b.md") == len(chunks_b)
    assert any("Kubernetes" in c.page_content for c in bm25.chunks)
    assert not any("Python 异步" in c.page_content for c in bm25.chunks)

    # 传空列表即删除单文档
    bm25.upsert("a.md", [])
    assert all(c.metadata["source"] == "b.md" for c in bm25.chunks)


def test_upsert_document_incremental_and_idempotent(tmp_path):
    emb = CountingKeywordEmbeddings()
    store = app.open_vectorstore(
        emb,
        tenant_id="t1",
        persist_directory=str(tmp_path / "chroma"),
    )

    # 1. 首次写入 a.md -> created，调用 1 次 embedding
    r1 = app.upsert_document(store, "文档A版本1内容", source="a.md", tenant_id="t1")
    assert r1["status"] == "created"
    assert emb.embed_doc_calls == 1

    # 2. 相同内容重复上传 -> unchanged，0 次 embedding 重算
    r2 = app.upsert_document(store, "文档A版本1内容", source="a.md", tenant_id="t1")
    assert r2["status"] == "unchanged"
    assert r2["added"] == 0
    assert emb.embed_doc_calls == 1

    # 3. 新增 b.md -> 只算 b.md 的 embedding，不重算 a.md
    emb.embedded_texts.clear()
    r3 = app.upsert_document(store, "文档B独立内容", source="b.md", tenant_id="t1")
    assert r3["status"] == "created"
    assert emb.embed_doc_calls == 2
    assert all("文档B" in t for t in emb.embedded_texts)

    # 4. 修改 a.md -> updated，旧版本被替换，b.md 完好保留
    r4 = app.upsert_document(store, "文档A版本2新内容", source="a.md", tenant_id="t1")
    assert r4["status"] == "updated"
    all_docs = store.get(include=["documents", "metadatas"])
    texts = all_docs["documents"]
    assert any("版本2" in t for t in texts)
    assert not any("版本1" in t for t in texts)
    assert any("文档B" in t for t in texts)


def test_sync_directory_prunes_deleted_files_without_dropping_collection(tmp_path):
    data_dir = tmp_path / "kb"
    data_dir.mkdir()
    (data_dir / "a.md").write_text("保留文档版本1", encoding="utf-8")
    (data_dir / "b.md").write_text("待删除文档", encoding="utf-8")

    emb = CountingKeywordEmbeddings()
    store = app.open_vectorstore(
        emb,
        tenant_id="sync_t",
        persist_directory=str(tmp_path / "chroma"),
    )

    chunks1 = app.sync_directory(store, data_dir=str(data_dir), tenant_id="sync_t")
    assert len(chunks1) == 2
    calls_after_init = emb.embed_doc_calls

    # 删除磁盘上的 b.md，再次 sync：b.md 从向量库清理，未改动的 a.md 零重算，原 store 句柄依然可用
    (data_dir / "b.md").unlink()
    chunks2 = app.sync_directory(store, data_dir=str(data_dir), tenant_id="sync_t")
    assert len(chunks2) == 1
    assert emb.embed_doc_calls == calls_after_init, "未改动文件不应重算 embedding"
    remaining = store.get(include=["metadatas"])
    assert [m["source"] for m in remaining["metadatas"]] == ["a.md"]


def test_fastapi_multitenant_isolation_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(app, "DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(
        api,
        "_shared_models",
        (CountingKeywordEmbeddings(), DummyReranker(), DummyEchoLLM()),
    )
    api._tenant_indexes.clear()
    api._pipeline = None
    api._rate_limiter.reset()

    client = TestClient(api.fastapi_app)

    # Alice 与 Bob 上传同名文件 secret.md，但内容完全不同
    r_alice = client.post(
        "/upload",
        headers={"X-Tenant-ID": "alice"},
        files={"file": ("secret.md", "alice 专属核心机密 9988".encode("utf-8"))},
    )
    assert r_alice.status_code == 200
    assert r_alice.json()["tenant_id"] == "alice"
    assert r_alice.json()["index_status"] == "created"

    r_bob = client.post(
        "/upload",
        headers={"X-Tenant-ID": "bob"},
        files={"file": ("secret.md", "bob 专属项目代号 7766".encode("utf-8"))},
    )
    assert r_bob.status_code == 200
    assert r_bob.json()["tenant_id"] == "bob"

    # 物理目录完全隔离
    assert (tmp_path / "data" / "tenants" / "alice" / "secret.md").is_file()
    assert (tmp_path / "data" / "tenants" / "bob" / "secret.md").is_file()

    # Alice 重复上传同内容 -> unchanged 幂等跳过
    r_alice_dup = client.post(
        "/upload",
        headers={"X-Tenant-ID": "alice"},
        files={"file": ("secret.md", "alice 专属核心机密 9988".encode("utf-8"))},
    )
    assert r_alice_dup.json()["index_status"] == "unchanged"

    # Alice 能查到 9988，查 Bob 的 7766 则被向量门限拒答（绝对零串扰）
    ans_a_own, ref_a_own = _read_sse(
        client.post("/chat", headers={"X-Tenant-ID": "alice"}, json={"question": "alice 9988"})
    )
    assert not ref_a_own and "9988" in ans_a_own and "7766" not in ans_a_own

    _, ref_a_cross = _read_sse(
        client.post("/chat", headers={"X-Tenant-ID": "alice"}, json={"question": "bob 7766"})
    )
    assert ref_a_cross, "Alice 绝不能检索到 Bob 的知识库"

    # Bob 能查到 7766，查 Alice 的 9988 同样被拒答
    ans_b_own, ref_b_own = _read_sse(
        client.post("/chat", headers={"X-Tenant-ID": "bob"}, json={"question": "bob 7766"})
    )
    assert not ref_b_own and "7766" in ans_b_own and "9988" not in ans_b_own

    # 删除 Alice 的 secret.md，不影响 Bob
    r_del = client.delete("/documents/secret.md", headers={"X-Tenant-ID": "alice"})
    assert r_del.status_code == 200
    assert r_del.json()["removed_chunks"] >= 1

    _, ref_a_after_del = _read_sse(
        client.post("/chat", headers={"X-Tenant-ID": "alice"}, json={"question": "alice 9988"})
    )
    assert ref_a_after_del, "删除后 Alice 的旧向量应立刻不可检索"

    ans_b_still, ref_b_still = _read_sse(
        client.post("/chat", headers={"X-Tenant-ID": "bob"}, json={"question": "bob 7766"})
    )
    assert not ref_b_still and "7766" in ans_b_still, "删除 Alice 文档不应影响 Bob"
