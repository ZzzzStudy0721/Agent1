"""RRF 融合纯函数测试：去重与排序（不加载模型、不调 API）。
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from langchain_core.documents import Document  # noqa: E402

import retrieval  # noqa: E402


def _doc(text):
    """构造独立对象——模拟同一段内容从不同数据源（Chroma / 内存）读出。"""
    return Document(page_content=text)


def test_rrf_merges_same_content_across_sources():
    """跨数据源去重：内容相同的 chunk 即使对象不同，也必须合并计分。

    回归测试（2026-10-11）：原实现用对象 id 做去重键，向量路（Chroma
    反序列化）与 BM25 路（内存原对象）的 id 永远不同，去重从未生效。
    """
    v = [_doc("同一段内容"), _doc("向量独有")]
    b = [_doc("同一段内容"), _doc("BM25 独有")]
    fused = retrieval.rrf_fusion(v, b, k=60, top_k=4)
    texts = [c.page_content for c in fused]
    assert texts == ["同一段内容", "向量独有", "BM25 独有"], (
        f"重复内容应合并为一条并排第一，实际：{texts}"
    )


def test_rrf_ranks_by_reciprocal_rank():
    """只在单路出现时，排名靠前的分数更高（1/(k+rank) 递减）。"""
    v = [_doc("向量第一"), _doc("向量第二"), _doc("向量第三")]
    fused = retrieval.rrf_fusion(v, [], k=60, top_k=3)
    assert [c.page_content for c in fused] == ["向量第一", "向量第二", "向量第三"]


def test_rrf_agreement_beats_single_list_top():
    """两路都命中的 chunk 胜过只在单路排第一的 chunk（共识优先）。"""
    v = [_doc("单路第一"), _doc("两路共识")]
    b = [_doc("两路共识")]
    fused = retrieval.rrf_fusion(v, b, k=60, top_k=2)
    assert [c.page_content for c in fused] == ["两路共识", "单路第一"]


def test_rrf_top_k_truncates():
    """top_k 截断生效，且不返回重复内容。"""
    v = [_doc(f"文档{i}") for i in range(10)]
    fused = retrieval.rrf_fusion(v, [], k=60, top_k=4)
    assert len(fused) == 4
    assert len({c.page_content for c in fused}) == 4
