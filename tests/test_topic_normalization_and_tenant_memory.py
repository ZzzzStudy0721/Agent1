"""话题归一化（固定 8 类目）与面试/记忆层多租户隔离测试：
1. 实测漂移样本（25 种自由话题名）100% 归入固定 8 大类目
2. normalize_topics 对同义漂移类目自动去重并补齐 8 个不重叠锚点
3. 跨场措辞漂移（如「混合检索架构」vs「混合检索管线」）下，新 strength 仍能覆盖旧 weakness
4. format_block 在零字面重合（如「Vibe Coding」vs「契约驱动开发」）下按归一化类目精准置顶
5. memory / history / session / export_report 多租户同时间戳零冲突与严格隔离
"""
import os
import sys

import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import agent
import history
import memory


class _DeterministicEmbeddings:
    @staticmethod
    def _vec(text: str) -> list[float]:
        v = [0.0] * 8
        for i, ch in enumerate(text):
            v[i % 8] += (ord(ch) % 13) + 1
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(memory, "_embeddings_factory", _DeterministicEmbeddings)
    monkeypatch.setattr(history, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "reports" / "history.json"))
    monkeypatch.setattr(agent, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(agent, "DATA_DIR", str(tmp_path / "data"))
    memory.reset_store()
    yield tmp_path
    memory.reset_store()


def _turn(round_no: int, action: str, topic: str, question: str = "提问") -> dict:
    return {"round": round_no, "action": action, "topic": topic, "question": question}


def test_all_25_empirical_drifted_topics_map_to_8_categories():
    """来自 _topic_drift_out.txt 连续 5 次实测抽取的全部 25 种漂移名称必须 100% 落入固定 8 类目。"""
    drifted_samples = {
        "混合检索架构": "检索架构",
        "混合检索管线": "检索架构",
        "Agent状态机": "Agent编排",
        "Agent状态机设计": "Agent编排",
        "状态机设计": "Agent编排",
        "程序护栏设计": "Agent编排",
        "评估体系设计": "评估与质量",
        "LLM评估体系": "评估与质量",
        "工程可观测性": "工程与运维",
        "工程化与CI": "工程与运维",
        "工程化基建": "工程与运维",
        "工程基础工具": "工程与运维",
        "开发工具链": "工程与运维",
        "系统性能优化": "工程与运维",
        "模型选型优化": "视觉与算法",
        "模型选型与优化": "视觉与算法",
        "视觉模型选型": "视觉与算法",
        "毕设项目深挖": "视觉与算法",
        "Web框架集成": "后端与全栈",
        "Web框架与交互": "后端与全栈",
        "全栈系统交付": "后端与全栈",
        "Python开发": "后端与全栈",
        "AI辅助开发": "AI辅助开发",
        "Vibe Coding": "AI辅助开发",
        "契约驱动开发": "AI辅助开发",
    }
    assert len(memory.TOPIC_CATEGORIES) == 8
    for raw_name, expected_cat in drifted_samples.items():
        got = memory.normalize_category(raw_name)
        assert got == expected_cat, f"{raw_name!r} -> {got!r}, expected {expected_cat!r}"
        assert got in memory.TOPIC_CATEGORIES


def test_normalize_topics_deduplicates_synonyms_and_pads_to_8():
    raw = [
        "混合检索架构：BM25与向量双路召回设计",
        "混合检索管线：RRF融合与重排消融",  # 与上一条同属「检索架构」，应被去重
        "Vibe Coding：接口契约驱动AI生成代码",
        "契约驱动开发：如何保障AI代码质量",  # 与上一条同属「AI辅助开发」，应被去重
    ]
    topics = agent.normalize_topics(raw, n=8)
    assert len(topics) == 8
    prefixes = [t.split("：", 1)[0] for t in topics]
    assert len(set(prefixes)) == 8
    assert set(prefixes) == set(memory.TOPIC_CATEGORIES)
    # 保留了第一条的自定义具体说明
    assert topics[0] == "检索架构：BM25与向量双路召回设计"
    assert topics[1] == "AI辅助开发：接口契约驱动AI生成代码"


def test_drifted_topic_strength_overwrites_old_weakness_in_recall(isolated_env):
    """第一场叫「混合检索架构」（弱项），第二场漂移成「混合检索管线」（强项），recall 必须由新强项覆盖旧弱项。"""
    weak_s1 = [
        _turn(1, "switch_topic", "混合检索架构：BM25与向量召回", "讲讲双路召回"),
        _turn(2, "followup", "混合检索架构：BM25与向量召回", "追问1"),
        _turn(3, "followup", "混合检索架构：BM25与向量召回", "追问2"),
        _turn(4, "followup", "混合检索架构：BM25与向量召回", "追问3"),
    ]
    strong_s2 = [
        _turn(1, "switch_topic", "混合检索管线：RRF融合与重排", "讲讲检索管线"),
    ]

    assert memory.remember(weak_s1, "默认", "20260101_1000") == 1
    assert memory.remember(strong_s2, "默认", "20260201_1000") == 1

    items = memory.recall("默认", "检索 召回 重排", k=8)
    cat_items = [it for it in items if it["category"] == "检索架构"]
    assert len(cat_items) == 1, f"同归一化类目未去重: {cat_items}"
    assert cat_items[0]["kind"] == "strength"
    assert cat_items[0]["stamp"] == "20260201_1000"


def test_format_block_hoists_category_match_despite_zero_char_overlap():
    """「Vibe Coding」与「契约驱动开发」字面零重合，但同属「AI辅助开发」，应被精准置顶。"""
    items = [
        {"text": "工程可观测性：连续追问 3 轮仍未答到要点", "topic": "工程可观测性", "kind": "weakness", "stamp": "1"},
        {"text": "Vibe Coding：首次提问即答得清楚", "topic": "Vibe Coding", "kind": "strength", "stamp": "2"},
    ]
    block = memory.format_block(items, topic="契约驱动开发：如何通过接口契约驱动AI写代码", k=2)
    lines = block.splitlines()
    assert lines[1] == "- Vibe Coding：首次提问即答得清楚"
    assert lines[2] == "- 工程可观测性：连续追问 3 轮仍未答到要点"


def test_memory_and_history_strict_tenant_isolation(isolated_env):
    """Alice 与 Bob 在同一时间戳结束面试：记忆 ID 不碰撞、recall / history / session / report 严格隔离。"""
    stamp = "20261212_0100"
    alice_weak = [
        _turn(1, "switch_topic", "检索架构：双路召回", "Q1"),
        _turn(2, "followup", "检索架构：双路召回", "Q2"),
        _turn(3, "followup", "检索架构：双路召回", "Q3"),
        _turn(4, "followup", "检索架构：双路召回", "Q4"),
    ]
    bob_strong = [
        _turn(1, "switch_topic", "检索架构：双路召回", "Q1"),
    ]

    assert memory.remember(alice_weak, "默认", stamp, tenant_id="alice") == 1
    assert memory.remember(bob_strong, "默认", stamp, tenant_id="bob") == 1

    alice_mem = memory.recall("默认", "检索", tenant_id="alice")
    bob_mem = memory.recall("默认", "检索", tenant_id="bob")
    default_mem = memory.recall("默认", "检索", tenant_id="default")

    assert len(alice_mem) == 1 and alice_mem[0]["kind"] == "weakness"
    assert len(bob_mem) == 1 and bob_mem[0]["kind"] == "strength"
    assert default_mem == [], "default 租户不应读到 alice/bob 的记忆"

    # 历史记录、会话明细与导出报告按租户物理隔离
    history.record_history({"rounds": 8, "technical_depth": 6}, tenant_id="alice")
    history.record_history({"rounds": 5, "technical_depth": 9}, tenant_id="bob")
    assert [h["technical_depth"] for h in history.load_history("alice")] == [6]
    assert [h["technical_depth"] for h in history.load_history("bob")] == [9]
    assert history.load_history("default") == []

    p_alice = history.save_session({"stamp": stamp, "who": "alice"}, tenant_id="alice")
    p_bob = history.save_session({"stamp": stamp, "who": "bob"}, tenant_id="bob")
    assert p_alice != p_bob
    assert [s["who"] for s in history.load_sessions("alice")] == ["alice"]
    assert [s["who"] for s in history.load_sessions("bob")] == ["bob"]

    agent.export_report.invoke(
        {"filename": "../escape.md", "content": "alice report", "tenant_id": "alice"}
    )
    expected_report = isolated_env / "reports" / "tenants" / "alice" / "escape.md"
    assert expected_report.is_file(), "报告应落在租户目录内并剥离 ../ 路径穿越"
