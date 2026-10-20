"""跨会话记忆的单元测试。

重点守三件事：

1. 规则抽取的判定边界（追问到护栏上限才是弱项，1-2 轮不记）；
2. 没有记忆时 prompt 与加记忆之前逐字相同 —— 记忆是可关闭特性；
3. 记忆层的任何异常都降级，不影响面试主流程。

存储相关测试用假 embedding，不加载真模型（CI 无网络也能跑）。
"""
import os
import sys

import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import memory


def _turn(round_no: int, action: str, topic: str, question: str = '') -> dict:
    return {'round': round_no, 'action': action, 'topic': topic, 'question': question}


def _weak_turns(topic: str = '检索：双路召回，BM25 加向量') -> list:
    """0 次追问会记成 strength，所以弱项用例必须凑满 3 次 followup。"""
    return [
        _turn(1, 'switch_topic', topic, '先聊聊检索'),
        _turn(2, 'followup', topic, '重排占多少毫秒'),
        _turn(3, 'followup', topic, '两路重叠率多少'),
        _turn(4, 'followup', topic, '各路径占比多少'),
    ]


# ---------------- 规则抽取 ----------------


def test_extract_weakness_when_followups_hit_guardrail():
    entries = memory.extract_entries(_weak_turns(), '默认', '20261020_1530')
    assert len(entries) == 1
    e = entries[0]
    assert e['kind'] == 'weakness'
    assert e['topic'] == '检索'  # 只留话题名，不带说明
    assert '3 轮' in e['text']
    assert e['evidence'] == '先聊聊检索'  # 锚点取首问，不取候选人回答
    assert e['stamp'] == '20261020_1530'


def test_extract_strength_when_no_followup():
    turns = [_turn(1, 'switch_topic', '毕设项目：车辆检测', '讲讲毕设')]
    entries = memory.extract_entries(turns, '默认', 's')
    assert [e['kind'] for e in entries] == ['strength']


def test_extract_skips_one_or_two_followups():
    turns = [
        _turn(1, 'switch_topic', '模型选型：为什么 YOLOv8n', '为什么选它'),
        _turn(2, 'followup', '模型选型：为什么 YOLOv8n', '对比了哪些'),
    ]
    assert memory.extract_entries(turns, '默认', 's') == []


def test_extract_ignores_rounds_without_topic():
    assert memory.extract_entries([_turn(1, 'followup', '', '自由提问')], '默认', 's') == []


def test_extract_handles_empty_turns():
    assert memory.extract_entries([], '默认', 's') == []
    assert memory.extract_entries(None, '默认', 's') == []


def test_extract_collapses_newlines_in_prompt_fragments():
    """记忆最终会拼进 prompt，条目里不能残留换行。"""
    turns = [_turn(1, 'switch_topic', '毕设\n项目：说明', '第一行\n第二行')]
    entries = memory.extract_entries(turns, '默认', 's')
    assert '\n' not in entries[0]['text']
    assert '\n' not in entries[0]['evidence']


# ---------------- prompt 渲染 ----------------


def test_format_block_empty_returns_empty_string():
    assert memory.format_block([]) == ''
    assert memory.format_block(None) == ''


def test_format_block_puts_current_topic_first():
    items = [
        {'text': '检索：弱', 'topic': '检索', 'kind': 'weakness', 'stamp': '1'},
        {'text': '毕设：强', 'topic': '毕设', 'kind': 'strength', 'stamp': '2'},
    ]
    lines = memory.format_block(items, topic='毕设：车辆检测', k=2).splitlines()
    assert lines[0].startswith('往期记录')
    assert lines[1] == '- 毕设：强'
    assert lines[2] == '- 检索：弱'


def test_format_block_falls_back_when_topic_does_not_match():
    items = [{'text': '甲：弱', 'topic': '甲', 'kind': 'weakness', 'stamp': '1'}]
    assert '- 甲：弱' in memory.format_block(items, topic='完全无关的话题')


def test_decision_prompt_unchanged_without_memory():
    """零回归：没有记忆时决策 prompt 里不能出现记忆块。"""
    import agent

    state = agent.init_state(topics=['检索：双路召回'])
    prompt = agent._decision_prompt(state)
    assert '往期记录' not in prompt
    assert '对话历史：' in prompt
    assert prompt.endswith('现在决定下一步。')


def test_decision_prompt_includes_memory_when_present():
    import agent

    state = agent.init_state(topics=['检索：双路召回'])
    block = memory.format_block(
        [{'text': '检索：弱', 'topic': '检索', 'kind': 'weakness', 'stamp': '1'}]
    )
    prompt = agent._decision_prompt(state, block)
    assert '往期记录' in prompt
    assert prompt.index('往期记录') < prompt.index('对话历史：')


# ---------------- 存储层（假 embedding） ----------------


class _FakeEmbeddings:
    """确定性假 embedding：只验存储 / 去重 / 分区逻辑，不验语义检索质量。"""

    @staticmethod
    def _vec(text: str) -> list:
        v = [0.0] * 8
        for i, ch in enumerate(text):
            v[i % 8] += (ord(ch) % 11) + 1
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def temp_store(tmp_path, monkeypatch):
    """把记忆库指到临时目录，并注入假 embedding（不下载模型）。"""
    monkeypatch.setattr(memory, 'DB_DIR', str(tmp_path))
    monkeypatch.setattr(memory, '_embeddings_factory', _FakeEmbeddings)
    memory.reset_store()
    yield
    memory.reset_store()


def test_remember_then_recall(temp_store):
    assert memory.remember(_weak_turns(), '默认', '20260101_1000') == 1
    items = memory.recall('默认', '检索 双路召回')
    assert items
    assert items[0]['topic'] == '检索'
    assert items[0]['kind'] == 'weakness'


def test_recall_keeps_latest_entry_per_topic(temp_store):
    """同话题只留最新一条 —— 这就是 strength 覆盖旧 weakness 的实现。"""
    memory.remember(_weak_turns(), '默认', '20260101_1000')
    memory.remember([_turn(1, 'switch_topic', '检索：双路召回', '再聊聊检索')], '默认', '20260201_1000')
    items = memory.recall('默认', '检索 双路召回', k=8)
    retrieval_items = [i for i in items if i['topic'] == '检索']
    assert len(retrieval_items) == 1
    assert retrieval_items[0]['kind'] == 'strength'


def test_recall_is_partitioned_by_job(temp_store):
    memory.remember(_weak_turns(), 'AI Agent 开发', '20260101_1000')
    assert memory.recall('算法工程师', '检索 双路召回') == []


def test_recall_degrades_on_store_error(monkeypatch):
    def boom():
        raise RuntimeError('db gone')

    monkeypatch.setattr(memory, '_get_store', boom)
    assert memory.recall('默认', '任意查询') == []


def test_remember_degrades_on_store_error(monkeypatch):
    def boom():
        raise RuntimeError('db gone')

    monkeypatch.setattr(memory, '_get_store', boom)
    assert memory.remember(_weak_turns(), '默认', '20260101_1000') == 0


def test_recall_skips_empty_query(temp_store):
    assert memory.recall('默认', '') == []
    assert memory.recall('默认', '   ') == []
