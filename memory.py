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
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from history import DEFAULT_JOB

logger = logging.getLogger(__name__)

COLLECTION = 'interview_memory'
DEFAULT_TENANT = 'default'
_TENANT_RE = re.compile(r'^[a-zA-Z0-9_-]{1,64}$')
DB_DIR = ''  # 留空则用 app.DB_DIR；测试指向临时目录
EMBED_MODEL = ''  # 留空则用 app.EMBED_MODEL

# 固定 8 大面试话题类目：消除 LLM 每场自由起名（如「混合检索架构」vs「混合检索管线」）
# 导致的跨会话记忆键漂移，保证同一领域的最新表现能稳定覆盖旧记录。
TOPIC_CATEGORIES = (
    '检索架构',
    'Agent编排',
    '评估与质量',
    '工程与运维',
    '视觉与算法',
    '后端与全栈',
    'AI辅助开发',
    '综合与规划',
)

_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        'AI辅助开发',
        ('vibe', 'ai辅助', 'ai 辅助', 'ai协作', 'ai 协作', '契约驱动', 'claude', 'codex', 'cursor', '辅助开发'),
    ),
    (
        '评估与质量',
        ('评估', '评测', 'judge', 'rubric', '消融', '测试集', '标定', '一致性'),
    ),
    (
        '检索架构',
        ('检索', 'rag', 'bm25', 'rrf', '向量', '重排', 'rerank', 'embedding', '召回', 'chunk', '知识库'),
    ),
    (
        'Agent编排',
        ('agent', '状态机', 'langgraph', '护栏', 'guardrail', '路由', '决策', 'tool', '记忆', '注入', '幻觉', '拒答'),
    ),
    (
        '视觉与算法',
        ('yolo', 'deepsort', '视觉', '目标检测', '跟踪', '测速', '车道', '车辆', '毕设', '模型选型', 'faster r-cnn', '卡尔曼', 'map'),
    ),
    (
        '工程与运维',
        ('可观测', 'langfuse', 'ci', 'actions', 'docker', '部署', '运维', '性能', '延迟', '并发', '限流', '基建', '工具', 'git', 'linux', '工程化', '工程落地'),
    ),
    (
        '后端与全栈',
        ('web', 'fastapi', 'flask', 'pyqt', 'streamlit', '前端', '后端', '全栈', '接口', 'restful', 'python开发', 'python 开发', '多租户', '鉴权'),
    ),
    (
        '综合与规划',
        ('难点', '挑战', '学习能力', '转方向', '职业规划', '规划', '定位', '沟通', '技术视野'),
    ),
)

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


def validate_tenant_id(tenant_id: str | None) -> str:
    """校验并规范化租户 ID（纯标准库实现，不引入重型依赖）。"""
    if tenant_id is None or not str(tenant_id).strip():
        return DEFAULT_TENANT
    tid = str(tenant_id).strip()
    if not _TENANT_RE.match(tid):
        raise ValueError(f'非法 tenant_id {tid!r}（仅允许 1-64 位字母、数字、下划线、连字符）')
    return tid


def _oneline(text: str) -> str:
    """把任意文本压成单行 —— 记忆最终会被拼进 prompt，不能带换行。"""
    return ' '.join(str(text or '').split())


def _topic_name(topic: str) -> str:
    """从 '名称：一句话说明' 里取名称，作为原始话题短名。"""
    return _oneline(topic).split('：')[0].split(':')[0].strip()


def normalize_category(topic: str) -> str:
    """将任意自由措辞的话题锚点映射到固定 8 大类目；完全无关的自定义词原样返回短名兜底。"""
    raw = _oneline(topic)
    if not raw:
        return ''
    name = _topic_name(raw)
    if name in TOPIC_CATEGORIES:
        return name
    name_low = name.lower()
    for category, keywords in _CATEGORY_RULES:
        if any(kw in name_low for kw in keywords):
            return category
    full_low = raw.lower()
    for category, keywords in _CATEGORY_RULES:
        if any(kw in full_low for kw in keywords):
            return category
    return name


def normalize_topic_anchor(anchor: str) -> str:
    """把 '自由名称：具体说明' 归一化为 '固定类目：具体说明'。"""
    raw = _oneline(anchor)
    if '：' not in raw and ':' not in raw:
        return normalize_category(raw)
    _, desc = re.split(r'[:：]', raw, maxsplit=1)
    cat = normalize_category(raw)
    return f'{cat}：{desc.strip()}' if desc.strip() else cat


def extract_entries(
    turns: list, job: str, stamp: str, tenant_id: str = DEFAULT_TENANT
) -> list:
    """把一场面试的轮次记录聚合成话题级记忆条目（纯函数，可单测）。

    turns 来自 agent._build_turns()，每条含 round / action / topic / question。

    规则：
    - 某话题的 followup 轮数 >= FOLLOWUP_WEAK_THRESHOLD -> weakness
      （撞到追问护栏上限，说明这个话题没答透）
    - 某话题一次提问就过（0 次追问）-> strength
    - 追问 1-2 轮属正常范围，不记 —— 记了只会让记忆库被噪音淹没
    """
    tid = validate_tenant_id(tenant_id)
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
        category = normalize_category(topic)
        entries.append(
            {
                'text': f'{name}：{note}',
                'topic': name,
                'category': category,
                'kind': kind,
                # 原文锚点取这个话题的第一句提问：面试官自己生成的文本，
                # 不含候选人回答原文（回答里有未公开的答法，不入库）
                'evidence': _oneline(rounds[0].get('question', '')),
                'job': job or DEFAULT_JOB,
                'stamp': stamp,
                'tenant_id': tid,
            }
        )
    return entries


def remember(
    turns: list, job: str, stamp: str, tenant_id: str = DEFAULT_TENANT
) -> int:
    """写入一场面试的记忆条目（按 tenant_id 隔离 ID 与元数据），返回写入条数。任何异常都降级为 0。"""
    try:
        tid = validate_tenant_id(tenant_id)
        entries = extract_entries(turns, job, stamp, tenant_id=tid)
        if not entries:
            return 0
        from langchain_core.documents import Document

        store = _get_store()
        docs = [
            Document(
                page_content=e['text'],
                metadata={
                    'tenant_id': tid,
                    'job': e['job'],
                    'topic': e['topic'],
                    'category': e['category'],
                    'kind': e['kind'],
                    'evidence': e['evidence'],
                    'stamp': e['stamp'],
                },
            )
            for e in entries
        ]
        ids = [f'mem_{tid}_{stamp}_{i}' for i in range(len(docs))]
        store.add_documents(docs, ids=ids)
        logger.info('memory: wrote %d entries (tenant=%s, stamp=%s)', len(docs), tid, stamp)
        return len(docs)
    except Exception as e:
        logger.warning('memory write failed (%s), interview continues', e)
        return 0


def recall(
    job: str, query: str, k: int = 8, tenant_id: str = DEFAULT_TENANT
) -> list:
    """按租户 + 岗位分区检索记忆，返回 [{text, topic, category, kind, stamp}]。异常返回 []。

    按归一化后的 8 大固定类目（category）去重，只保留最新一条（最近一场覆盖更早的）——
    彻底解决 LLM 话题措辞漂移（如「混合检索架构」vs「混合检索管线」）导致旧弱项无法被新强项覆盖的问题。
    """
    if not query or not query.strip():
        return []
    try:
        tid = validate_tenant_id(tenant_id)
        store = _get_store()
        if tid == DEFAULT_TENANT:
            # 兼容历史未带 tenant_id 字段的旧 default 数据，在 Python 层过滤非 default 租户
            where = {'job': job} if job else None
        else:
            where = {'$and': [{'tenant_id': tid}, {'job': job}]} if job else {'tenant_id': tid}
        # 多取几倍候选：去重后还要够 k 条
        docs = store.similarity_search(query, k=k * 4, filter=where)
    except Exception as e:
        logger.warning('memory recall failed (%s), running without memory', e)
        return []

    best: dict = {}
    for idx, doc in enumerate(docs):
        doc_tid = doc.metadata.get('tenant_id', DEFAULT_TENANT)
        if doc_tid != tid:
            continue
        raw_topic = doc.metadata.get('topic', '')
        cat = doc.metadata.get('category') or normalize_category(raw_topic)
        prev = best.get(cat)
        if prev is None or doc.metadata.get('stamp', '') > prev[1].metadata.get('stamp', ''):
            best[cat] = (idx, doc)
    ordered = sorted(best.values(), key=lambda item: item[0])
    return [
        {
            'text': doc.page_content,
            'topic': doc.metadata.get('topic', ''),
            'category': doc.metadata.get('category') or normalize_category(doc.metadata.get('topic', '')),
            'kind': doc.metadata.get('kind', ''),
            'stamp': doc.metadata.get('stamp', ''),
        }
        for _, doc in ordered[:k]
    ]


def format_block(items: list, topic: str = '', k: int = 3) -> str:
    """把记忆条目渲染成 prompt 片段；无记忆时返回空串（调用方据此保持原 prompt）。

    优先按归一化后的 8 大类目对齐并置顶当前话题的历史表现（即使两场措辞不同也能命中），
    未命中时按检索相关度兜底。
    """
    if not items:
        return ''
    name = _topic_name(topic)
    target_cat = normalize_category(topic)
    if name:
        def _matches(it: dict) -> bool:
            it_topic = it.get('topic', '')
            it_cat = it.get('category') or normalize_category(it_topic)
            return (bool(target_cat) and it_cat == target_cat) or (name in it_topic)

        hit = [it for it in items if _matches(it)]
        rest = [it for it in items if not _matches(it)]
    else:
        hit, rest = [], items
    picked = (hit + rest)[:k]
    if not picked:
        return ''
    lines = '\n'.join(f'- {_oneline(it["text"])}' for it in picked)
    return f'往期记录（同一岗位的历史表现，供出题参考）：\n{lines}'


def _known_stamps(tenant_id: str = DEFAULT_TENANT) -> set:
    """指定租户已回填过的场次戳。重复跑 backfill 时跳过，避免同一个 id 写两次。"""
    try:
        tid = validate_tenant_id(tenant_id)
        got = _get_store().get(include=['metadatas'])
        return {
            m.get('stamp')
            for m in (got.get('metadatas') or [])
            if m and m.get('tenant_id', DEFAULT_TENANT) == tid
        }
    except Exception as e:
        logger.warning('memory stamp lookup failed (%s)', e)
        return set()


def backfill(
    sessions_dir: str = '', job: str = DEFAULT_JOB, tenant_id: str = DEFAULT_TENANT
) -> int:
    """把指定租户 reports/.../sessions/ 下的历史面试全部转成记忆条目（冷启动用）。"""
    tid = validate_tenant_id(tenant_id)
    if not sessions_dir:
        if tid == DEFAULT_TENANT:
            sessions_dir = os.path.join(BASE_DIR, 'reports', 'sessions')
        else:
            sessions_dir = os.path.join(BASE_DIR, 'reports', 'tenants', tid, 'sessions')
    if not os.path.isdir(sessions_dir):
        print(f'没有找到会话目录：{sessions_dir}')
        return 0
    known = _known_stamps(tid)
    total = 0
    for name in sorted(os.listdir(sessions_dir)):
        if not name.endswith('.json'):
            continue
        with open(os.path.join(sessions_dir, name), encoding='utf-8') as f:
            data = json.load(f)
        stamp = data.get('stamp') or os.path.splitext(name)[0]
        if stamp in known:
            continue
        total += remember(data.get('turns') or [], data.get('job') or job, stamp, tenant_id=tid)
        known.add(stamp)
    print(f'回填完成：{total} 条记忆')
    return total


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    backfill()
