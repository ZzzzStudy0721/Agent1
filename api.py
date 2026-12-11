"""FastAPI 服务层（WBS 5.1）：/chat 问答接口 + /upload 知识上传接口。

运行：uvicorn api:fastapi_app --host 127.0.0.1 --port 8000
"""
import asyncio
import collections
import hmac
import json
import logging
import os
import sys
import time

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

import app
import models
import retrieval
from settings import get_settings

fastapi_app = FastAPI(title="Interview Mock RAG Agent API", version="0.3.0")

logger = logging.getLogger(__name__)

_pipeline = None  # 兼容旧测试哨兵（设为 None 时触发租户索引缓存失效）
_shared_models = None  # 全局共享重型模型单例：(embeddings, reranker, llm)
_tenant_indexes: dict[str, tuple[Chroma, retrieval.BM25Index]] = {}  # 租户隔离索引：tenant_id -> (store, bm25)
_pipeline_lock = asyncio.Lock()  # 保护索引初始化与增量更新的并发安全


class _RateLimiter:
    """轻量级内存滑动窗口限流器（按客户端 IP 统计最近 60 秒请求数）。"""

    def __init__(self) -> None:
        self._hits: dict[str, collections.deque[float]] = collections.defaultdict(
            collections.deque
        )

    def check(self, key: str, limit: int, window_sec: float = 60.0) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        q = self._hits[key]
        cutoff = now - window_sec
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def reset(self) -> None:
        self._hits.clear()


_rate_limiter = _RateLimiter()
_STREAM_END = object()


class _CircuitBreaker:
    """三态熔断器（closed -> open -> half_open -> closed），保护上游 LLM 故障时不拖垮工作线程。"""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._failures = 0
        self._state = "closed"
        self._opened_at = 0.0
        self._half_open_in_flight = False

    @property
    def state(self) -> str:
        return self._state

    @property
    def failures(self) -> int:
        return self._failures

    def allow_request(self, threshold: int, recovery_sec: float) -> bool:
        if threshold <= 0:
            return True
        if self._state == "closed":
            return True
        if self._state == "open":
            if self._clock() - self._opened_at >= recovery_sec:
                self._state = "half_open"
                self._half_open_in_flight = True
                return True
            return False
        # half_open 状态仅放行单个探测请求，其余并发请求继续快速失败
        if not self._half_open_in_flight:
            self._half_open_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._state = "closed"
        self._half_open_in_flight = False

    def record_failure(self, threshold: int) -> None:
        self._half_open_in_flight = False
        if threshold <= 0:
            return
        self._failures += 1
        if self._state == "half_open" or self._failures >= threshold:
            self._state = "open"
            self._opened_at = self._clock()

    def reset(self) -> None:
        self._failures = 0
        self._state = "closed"
        self._opened_at = 0.0
        self._half_open_in_flight = False


_llm_breaker = _CircuitBreaker()


def _verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """当配置了 API_KEY 时，强制校验 X-API-Key 请求头。"""
    expected = get_settings().api_key.strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="无效或缺失 API Key")


def _enforce_rate_limit(request: Request) -> None:
    """按客户端 IP 限流，超限返回 429。"""
    limit = get_settings().rate_limit_rpm
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip, limit):
        raise HTTPException(
            status_code=429,
            detail="请求过于频繁，请稍后再试",
            headers={"Retry-After": "60"},
        )


def _resolve_tenant_id(
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
) -> str:
    """解析并校验 X-Tenant-ID 请求头；未传归入 default，非法字符（如路径穿越）返回 400。"""
    try:
        return app.validate_tenant_id(x_tenant_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _get_shared_models():
    """全局只加载一次 Embedding / Reranker / LLM 客户端，避免多租户重复占显存与内存。"""
    global _shared_models
    if _shared_models is None:
        _shared_models = (
            HuggingFaceEmbeddings(model_name=app.EMBED_MODEL),
            retrieval.Reranker(),
            models.get_chat_model(temperature=0.1),
        )
    return _shared_models


def get_pipeline(tenant_id: str = app.DEFAULT_TENANT):
    """按租户获取隔离的 (store, bm25, reranker, llm)，首次加载时与磁盘做增量对齐。"""
    global _pipeline
    tid = app.validate_tenant_id(tenant_id)
    if _pipeline is None and _tenant_indexes:
        _tenant_indexes.clear()

    embeddings, reranker, llm = _get_shared_models()
    if tid not in _tenant_indexes:
        store = app.open_vectorstore(embeddings, tenant_id=tid)
        chunks = app.sync_directory(store, tenant_id=tid)
        _tenant_indexes[tid] = (store, retrieval.BM25Index(chunks))

    store, bm25 = _tenant_indexes[tid]
    result = (store, bm25, reranker, llm)
    if tid == app.DEFAULT_TENANT or _pipeline is None:
        _pipeline = result
    return result


def _upsert_tenant_doc(tenant_id: str, filename: str, content: bytes, text: str) -> dict:
    """在锁内原子执行：初始化既有租户索引 -> 文件落盘 -> 单文档增量向量入库 -> BM25 刷新。"""
    store, bm25, _, _ = get_pipeline(tenant_id)
    tenant_dir = app.get_tenant_data_dir(tenant_id)
    os.makedirs(tenant_dir, exist_ok=True)
    path = os.path.join(tenant_dir, filename)
    with open(path, "wb") as f:
        f.write(content)
    info = app.upsert_document(store, text, source=filename, tenant_id=tenant_id)
    bm25.upsert(filename, info["doc_chunks"])
    return {
        "saved": filename,
        "tenant_id": tenant_id,
        "index_status": info["status"],
        "doc_chunks": info["chunks"],
        "chunks": len(bm25.chunks),
    }


def _delete_tenant_doc(tenant_id: str, filename: str) -> dict | None:
    """在锁内原子执行：移除磁盘文件 + 按 source 精确清理向量与 BM25 索引。"""
    tenant_dir = app.get_tenant_data_dir(tenant_id)
    path = os.path.join(tenant_dir, filename)
    if not os.path.isfile(path):
        return None
    store, bm25, _, _ = get_pipeline(tenant_id)
    os.remove(path)
    existing = store.get(where={"source": filename}, include=[])
    ids = existing.get("ids") or []
    if ids:
        store.delete(ids=ids)
    bm25.upsert(filename, [])
    return {
        "deleted": filename,
        "tenant_id": tenant_id,
        "removed_chunks": len(ids),
        "chunks": len(bm25.chunks),
    }


class ChatRequest(BaseModel):
    question: str


def _sse(payload: dict) -> str:
    """格式化一条 server-sent event。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@fastapi_app.get("/health")
async def health() -> dict:
    """健康检查探针（免鉴权、不计入限流），供 Docker / 负载均衡探测。"""
    return {
        "status": "ok",
        "pipeline_ready": _pipeline is not None,
        "active_tenants": len(_tenant_indexes),
        "llm_circuit": _llm_breaker.state,
    }


@fastapi_app.post(
    "/chat",
    dependencies=[Depends(_verify_api_key), Depends(_enforce_rate_limit)],
)
async def chat(
    req: ChatRequest,
    tenant_id: str = Depends(_resolve_tenant_id),
) -> StreamingResponse:
    """通过 SSE 流式返回回答（按 X-Tenant-ID 隔离租户知识库，含检索超时与上游 LLM 熔断降级）。"""
    cfg = get_settings()
    try:
        async with asyncio.timeout(cfg.retrieval_timeout_sec):
            async with _pipeline_lock:
                store, bm25, reranker, llm = await asyncio.to_thread(get_pipeline, tenant_id)
    except TimeoutError as e:
        logger.error("pipeline init timed out (tenant=%s)", tenant_id)
        raise HTTPException(status_code=504, detail="知识库加载超时，请稍后重试") from e
    except Exception as e:
        logger.exception("pipeline init failed (tenant=%s): %s", tenant_id, e)
        raise HTTPException(status_code=503, detail="知识库初始化失败，请稍后重试") from e

    try:
        refused, docs = await asyncio.wait_for(
            asyncio.to_thread(app.retrieve_or_refuse, req.question, store, bm25, reranker),
            timeout=cfg.retrieval_timeout_sec,
        )
    except TimeoutError as e:
        logger.error("retrieval timed out (tenant=%s, q=%r)", tenant_id, req.question[:30])
        raise HTTPException(status_code=504, detail="检索超时，请稍后重试") from e
    except Exception as e:
        logger.exception("retrieval failed (tenant=%s): %s", tenant_id, e)
        raise HTTPException(status_code=503, detail="检索失败，请稍后重试") from e

    # 优雅降级：本地向量门限判定拒答时无需调用上游 LLM，即使 LLM 处于熔断状态也照常服务
    if refused:
        def sse_refused():
            yield _sse({"answer": app.REFUSAL, "refused": True})

        return StreamingResponse(sse_refused(), media_type="text/event-stream")

    if not _llm_breaker.allow_request(cfg.cb_failure_threshold, cfg.cb_recovery_sec):
        retry_after = str(max(1, int(cfg.cb_recovery_sec)))
        raise HTTPException(
            status_code=503,
            detail="上游模型服务熔断保护中，请稍后重试",
            headers={"Retry-After": retry_after},
        )

    async def sse_answer():
        try:
            async with asyncio.timeout(cfg.llm_stream_timeout_sec):
                it = iter(app.stream_answer(req.question, docs, llm))
                while True:
                    chunk = await asyncio.to_thread(next, it, _STREAM_END)
                    if chunk is _STREAM_END:
                        break
                    yield _sse({"chunk": chunk})
            _llm_breaker.record_success()
            yield _sse({"done": True})
        except TimeoutError:
            _llm_breaker.record_failure(cfg.cb_failure_threshold)
            logger.error("LLM stream timed out (tenant=%s)", tenant_id)
            yield _sse({"error": "LLM 生成超时，请稍后重试", "code": "timeout"})
        except Exception as e:
            _llm_breaker.record_failure(cfg.cb_failure_threshold)
            logger.exception("LLM stream failed: %s", e)
            yield _sse({"error": "LLM 调用失败，请稍后重试", "code": "upstream_error"})

    return StreamingResponse(sse_answer(), media_type="text/event-stream")


@fastapi_app.post(
    "/upload",
    dependencies=[Depends(_verify_api_key), Depends(_enforce_rate_limit)],
)
async def upload(
    file: UploadFile = File(...),
    tenant_id: str = Depends(_resolve_tenant_id),
) -> dict:
    """把 md/txt/pdf 文件保存进对应租户知识库，并按文档哈希做增量索引（无需全量删库重建）。"""
    if not file.filename or not file.filename.endswith((".md", ".txt", ".pdf")):
        raise HTTPException(status_code=400, detail="只支持 .md / .txt / .pdf 文件")
    safe_name = os.path.basename(file.filename)
    content = await file.read()
    max_bytes = get_settings().max_upload_bytes
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"文件大小超过限制（最大 {max_bytes // (1024 * 1024) or 1}MB）",
        )
    # 预提取文字：既能在落盘前拦截空白/扫描版 PDF，又能直接把文本喂给增量索引，避免二次解析磁盘
    try:
        text = app.extract_text(content, safe_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    async with _pipeline_lock:
        result = await asyncio.to_thread(
            _upsert_tenant_doc, tenant_id, safe_name, content, text
        )
    logger.info(
        "uploaded %s (tenant=%s, status=%s, total_chunks=%d)",
        safe_name,
        tenant_id,
        result["index_status"],
        result["chunks"],
    )
    return result


@fastapi_app.delete(
    "/documents/{filename}",
    dependencies=[Depends(_verify_api_key), Depends(_enforce_rate_limit)],
)
async def delete_document(
    filename: str,
    tenant_id: str = Depends(_resolve_tenant_id),
) -> dict:
    """从指定租户的知识库与向量索引中精确删除单篇文档。"""
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name:
        raise HTTPException(status_code=400, detail="非法文件名")
    async with _pipeline_lock:
        result = await asyncio.to_thread(_delete_tenant_doc, tenant_id, safe_name)
    if result is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return result
