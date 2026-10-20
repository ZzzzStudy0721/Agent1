"""检索链路压测：量延迟分位数与并发吞吐，不调用 LLM。

走的是 app.retrieve_or_refuse()，和真实问答完全同一条路径
（向量门限 → 双路召回 → RRF → CrossEncoder 重排），
所以这里的数字可以直接回答「检索层能扛多少请求」。

用法：
    python tests/bench_retrieval.py        # 默认 23 题 × 2 轮
    python tests/bench_retrieval.py 5      # 23 题 × 5 轮
"""
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_chroma import Chroma  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

import app  # noqa: E402
import retrieval  # noqa: E402

EVAL_SET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_set.json")


def pct(xs: list, p: float) -> float:
    """分位数（线性插值），p 取 0-100。"""
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load_pipeline():
    """加载持久化索引与两个本地模型；不重建索引，避免压测顺带改数据。"""
    embeddings = HuggingFaceEmbeddings(model_name=app.EMBED_MODEL)
    chunks = app.load_and_chunk()
    store = Chroma(
        embedding_function=embeddings,
        persist_directory=app.DB_DIR,
        collection_name=app.COLLECTION,
    )
    return store, retrieval.BM25Index(chunks), retrieval.Reranker()


def main(argv: list) -> None:
    rounds = int(argv[1]) if len(argv) > 1 else 2
    with open(EVAL_SET, encoding="utf-8") as f:
        questions = [q["question"] for q in json.load(f)]

    t0 = time.perf_counter()
    store, bm25, reranker = load_pipeline()
    print(f"[i] 索引加载 {time.perf_counter() - t0:.1f}s | {len(questions)} 题 × {rounds} 轮")

    # 预热：第一次调用含模型首帧推理开销，不计入统计
    app.retrieve_or_refuse(questions[0], store, bm25, reranker)

    lat, refused = [], 0
    t_start = time.perf_counter()
    for _ in range(rounds):
        for q in questions:
            s = time.perf_counter()
            is_refused, _docs = app.retrieve_or_refuse(q, store, bm25, reranker)
            lat.append(time.perf_counter() - s)
            refused += is_refused
    wall = time.perf_counter() - t_start

    print("\n=== 串行 ===")
    print(f"  请求 {len(lat)} | 总耗时 {wall:.1f}s | 吞吐 {len(lat) / wall:.2f} req/s")
    print(
        f"  平均 {statistics.mean(lat) * 1000:.0f} ms"
        f" | P50 {pct(lat, 50) * 1000:.0f} ms"
        f" | P95 {pct(lat, 95) * 1000:.0f} ms"
    )
    print(f"  拒答 {refused}/{len(lat)}")

    # 并发：本地 CPU 推理，线程数超过物理核数通常不再涨
    qs = questions * rounds
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda q: app.retrieve_or_refuse(q, store, bm25, reranker), qs))
    w = time.perf_counter() - t
    print("\n=== 并发 4 线程 ===")
    print(f"  请求 {len(qs)} | 总耗时 {w:.1f}s | 吞吐 {len(qs) / w:.2f} req/s")


if __name__ == "__main__":
    main(sys.argv)
