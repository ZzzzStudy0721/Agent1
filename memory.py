"""跨会话记忆：把每场面试里各话题的表现聚合成记忆条目，供后续面试出题参考。

三条设计约束，改动前先读：

1. 记忆只注入「出题」和「决策」两处 prompt，**绝不注入评分 prompt**。
   否则上一场的低分会带进下一场的评分，三场下来分数只会一路下滑。
2. 抽取走规则、不调 LLM：某话题追问到护栏上限本身就是硬信号，不需要模型
   判断。每场额外成本为 0，且逻辑可以写单测。
3. 记忆层的任何异常都降级为空记忆 —— 记忆是锦上添花，不能挡住面试主流程。

存储复用项目现有的 bge-small-zh embedding 和 ChromaDB，只是换成独立
collection（`interview_memory`），与知识库检索（`kb_full`）互不干扰。
"""
import json
import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from history import DEFAULT_JOB

logger = logging.getLogger(__name__)

COLLECTION = 'interview_memory'
DB_DIR = ''  # 留空则用 app.DB_DIR；测试指向临时目录
EMBED_MODEL = ''  # 留空则用 app.EMBED_MODEL

# 与 app.py / langchain 相关的 import 一律延迟到 _get_store()：顶层 import 会把
# torch 拖进纯逻辑测试，也让 memory 无法被轻量脚本复用（同 history.py 的处理）。

# 与 agent.MAX_FOLLOWUPS 保持一致：同一话题被追问到护栏上限 = 没答透。
FOLLOWUP_WEAK_THRESHOLD = 3

_store = None
_embeddings_factory = None  # 测试注入假 embedding，避免在单测里加载真模型


def reset_store() -> None:
    """丢弃缓存的向量库句柄（测试换 DB_DIR 后用，类比 agent.reset_checker）。"""
    global _store
    _store = None


def _get_store():
    """懒加载记忆向量库；collection 不存在时 Chroma 会自动创建。"""
    global _store
    if _store is not None:
        return _store
    from langchain_chroma import Chroma

    if _embeddings_factory is not None:
        embeddings = _embeddings_factory()
    else:
        # 先 import app：它在 import 时 load_dotenv，HF_ENDPOINT 镜像才生效
        import app
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL or app.EMBED_MODEL)
    persist_dir = DB_DIR
    if not persist_dir:
        import app

        persist_dir = app.DB_DIR
    _store = Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name=COLLECTION,
    )
    return _store


def _oneline(text: str) -> str:
    """把任意文本压成单行 —— 记忆最终会被拼进 prompt，不能带换行。"""
    return ' '.join(str(text or '').split())


def _topic_name(topic: str) -> str:
    """从 '名称：一句话说明' 里取名称，作为跨场对齐的键。"""
    return _oneline(topic).split('：')[0].split(':')[0].strip()


def extract_entries(turns: list, job: str, stamp: str) -> list:
    """把一场面试的轮次记录聚合成话题级记忆条目（纯函数，可单测）。

    turns 来自 agent._build_turns()，每条含 round / action / topic / question。

    规则：
    - 某话题的 followup 轮数 >= FOLLOWUP_WEAK_THRESHOLD -> weakness
      （撞到追问护栏上限，说明这个话题没答透）
    - 某话题一次提问就过（0 次追问）-> strength
    - 追问 1-2 轮属正常范围，不记 —— 记了只会让记忆库被噪音淹没
    """
    by_topic: dict = {}
    for t in turns or []:
        topic = _oneline(t.get('topic', ''))
        if not topic:
            continue
        by_topic.setdefault(topic, []).append(t)

    entries = []
    for topic, rounds in by_topic.items():
        followups = sum(1 for t in rounds if t.get('action') == 'followup')
        if followups >= FOLLOWUP_WEAK_THRESHOLD:
            kind = 'weakness'
            note = f'连续追问 {followups} 轮仍未答到要点'
        elif followups == 0:
            kind = 'strength'
            note = '首次提问即答得清楚'
        else:
            continue
        name = _topic_name(topic)
        entries.append(
            {
                'text': f'{name}：{note}',
                'topic': name,
                'kind': kind,
                # 原文锚点取这个话题的第一句提问：面试官自己生成的文本，
                # 不含候选人回答原文（回答里有未公开的答法，不入库）
                'evidence': _oneline(rounds[0].get('question', '')),
                'job': job or DEFAULT_JOB,
                'stamp': stamp,
            }
        )
    return entries


def remember(turns: list, job: str, stamp: str) -> int:
    """写入一场面试的记忆条目，返回写入条数。任何异常都降级为 0。"""
    try:
        entries = extract_entries(turns, job, stamp)
        if not entries:
            return 0
        from langchain_core.documents import Document

        store = _get_store()
        docs = [
            Document(
                page_content=e['text'],
                metadata={
                    'job': e['job'],
                    'topic': e['topic'],
                    'kind': e['kind'],
                    'evidence': e['evidence'],
                    'stamp': e['stamp'],
                },
            )
            for e in entries
        ]
        ids = [f'mem_{stamp}_{i}' for i in range(len(docs))]
        store.add_documents(docs, ids=ids)
        logger.info('memory: wrote %d entries (%s)', len(docs), stamp)
        return len(docs)
    except Exception as e:
        logger.warning('memory write failed (%s), interview continues', e)
        return 0


def recall(job: str, query: str, k: int = 8) -> list:
    """按岗位分区检索记忆，返回 [{text, topic, kind, stamp}]。异常返回 []。

    同一话题只保留最新一条（最近一场覆盖更早的）—— 这就是「strength
    覆盖 weakness」的实现，不做 LLM 冲突消解。
    """
    if not query or not query.strip():
        return []
    try:
        store = _get_store()
        where = {'job': job} if job else None
        # 多取几倍候选：去重后还要够 k 条
        docs = store.similarity_search(query, k=k * 3, filter=where)
    except Exception as e:
        logger.warning('memory recall failed (%s), running without memory', e)
        return []

    best: dict = {}
    for idx, doc in enumerate(docs):
        key = doc.metadata.get('topic', '')
        prev = best.get(key)
        if prev is None or doc.metadata.get('stamp', '') > prev[1].metadata.get('stamp', ''):
            best[key] = (idx, doc)
    ordered = sorted(best.values(), key=lambda item: item[0])
    return [
        {
            'text': doc.page_content,
            'topic': doc.metadata.get('topic', ''),
            'kind': doc.metadata.get('kind', ''),
            'stamp': doc.metadata.get('stamp', ''),
        }
        for _, doc in ordered[:k]
    ]


def format_block(items: list, topic: str = '', k: int = 3) -> str:
    """把记忆条目渲染成 prompt 片段；无记忆时返回空串（调用方据此保持原 prompt）。

    与当前话题字面相关的条目置顶。话题名每场由 LLM 现抽、措辞会漂，
    所以只做排序不做过滤 —— 匹配不上就按检索相关度兜底，不会漏。
    """
    if not items:
        return ''
    name = _topic_name(topic)
    if name:
        hit = [it for it in items if name in it['topic']]
        rest = [it for it in items if name not in it['topic']]
    else:
        hit, rest = [], items
    picked = (hit + rest)[:k]
    if not picked:
        return ''
    lines = '\n'.join(f'- {_oneline(it["text"])}' for it in picked)
    return f'往期记录（同一岗位的历史表现，供出题参考）：\n{lines}'


def _known_stamps() -> set:
    """已回填过的场次戳。重复跑 backfill 时跳过，避免同一个 id 写两次。"""
    try:
        got = _get_store().get(include=['metadatas'])
        return {m.get('stamp') for m in (got.get('metadatas') or []) if m}
    except Exception as e:
        logger.warning('memory stamp lookup failed (%s)', e)
        return set()


def backfill(sessions_dir: str = '', job: str = DEFAULT_JOB) -> int:
    """把 reports/sessions/ 下的历史面试全部转成记忆条目（冷启动用）。"""
    sessions_dir = sessions_dir or os.path.join(BASE_DIR, 'reports', 'sessions')
    if not os.path.isdir(sessions_dir):
        print(f'没有找到会话目录：{sessions_dir}')
        return 0
    known = _known_stamps()
    total = 0
    for name in sorted(os.listdir(sessions_dir)):
        if not name.endswith('.json'):
            continue
        with open(os.path.join(sessions_dir, name), encoding='utf-8') as f:
            data = json.load(f)
        stamp = data.get('stamp') or os.path.splitext(name)[0]
        if stamp in known:
            continue
        total += remember(data.get('turns') or [], data.get('job') or job, stamp)
        known.add(stamp)
    print(f'回填完成：{total} 条记忆')
    return total


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    backfill()
