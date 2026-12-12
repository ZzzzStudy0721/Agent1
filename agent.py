"""面试官 agent（M3, v2）：由循环状态机驱动的自由形式面试。

两个图共用同一批节点：

- build_turn_graph()：把面试官的一轮对话建成一个 DAG —— guardrails -> LLM 决策
  （结构化输出）-> interviewer 节点（追问或切换话题）| wrap 节点
  （复盘 + 证据核验 + 报告导出）。供逐轮驱动器使用。
- build_interview_graph()：完整的对话循环。START -> 准备话题
  -> greet -> interrupt() 等待候选人回答 -> 一轮对话（上面那个 DAG
  作为子图）-> 回到 interrupt()，直到 wrap 结束面试。
  这是 LangGraph Harness 的入口（`langgraph dev`）：thread 状态会被
  checkpoint，因此调试 UI 可以跨多次运行驱动整场面试。

程序化 guardrails（话题覆盖、轮数上限）能防止自由形式的
对话跑偏（WBS 4.2/4.4）。
"""

import logging
import operator
import os
import re
import sys
import time
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import app
from history import DEFAULT_JOB, SCORE_DIMENSIONS, record_history, save_session
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
import memory
import models
from pydantic import BaseModel, Field
import retrieval

DATA_DIR = os.path.join(BASE_DIR, 'data')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# 由 UI 上传流程写入的专用面试输入。当它们存在时，
# 话题锚点只从中提取，而不再来自整个 data/ 目录，
# 这样刚上传的简历就能驱动面试，
# 知识库的其余部分则继续为证据核验服务。
UPLOADED_RESUME = 'uploaded_resume.md'
UPLOADED_JD = 'uploaded_JD.md'

logger = logging.getLogger(__name__)

MAX_ROUNDS = 20  # 面试官轮数的硬上限（guardrail）
MAX_FOLLOWUPS = 3  # 每个话题追问轮数的硬上限（guardrail）
EARLY_EXIT_COMMANDS = ('quit', 'exit', 'q', '结束面试', '__finish__')

# 回答充分性硬规则：字数低于阈值、或命中回避话术，就强制追问。
# 实测 LLM 决策会把「候选人答不出来」读成「这个话题聊透了」，
# 导致含糊回答的追问率反而低于充分回答（good 70% vs evasive 60%）。
# prompt 改了两轮都没扭转，所以用一个确定性规则兜底。
MIN_SUBSTANTIVE_CHARS = 20
_VAGUE_MARKERS = (
    '不记得',
    '不知道',
    '记不清',
    '没怎么',
    '不重要',
    '还行',
    '还可以',
    '差不多',
    '普通做法',
    '那样做',
    '大家都满意',
    '态度决定',
)


def _needs_followup(answer: str) -> bool:
    """回答是否明显没展开，以至于必须追问。

    只做「明显不够充分」的判定，拿不准的一律交回 LLM：规则误判的代价
    是追问了一个其实答得不错的候选人，比反过来更可控。
    """
    text = re.sub(r'\s+', '', answer or '')
    if not text:
        return False  # 没有回答的情况不归这里管
    if len(text) < MIN_SUBSTANTIVE_CHARS:
        return True
    return any(marker in text for marker in _VAGUE_MARKERS)

GREETING = (
    '你好，我是你的 AI 面试官。今天围绕你的简历和岗位 JD 自由提问，没有固定题单。'
    '请先简单介绍一下你自己，我会根据你的回答深入追问。'
)

# 当用户持续向一个已结束的面试 thread 发消息时展示。
FINISHED_NOTE = '本次面试已结束，复盘报告见上方。如需重新开始，请在调试界面新建一个 Thread。'

# 当 data/ 为空或话题抽取失败时的兜底话题锚点（与 memory.TOPIC_CATEGORIES 固定 8 大类目一一对齐）。
DEFAULT_TOPICS = [
    '检索架构：BM25 与向量混合检索、RRF 融合与重排设计',
    'Agent编排：LangGraph 状态机、决策路由与程序护栏机制',
    '评估与质量：LLM-as-judge 评测指标设计与消融实验验证',
    '工程与运维：可观测性追踪、自动化测试 CI 与容器化部署',
    '视觉与算法：YOLOv8n 模型选型优化与 DeepSORT 多目标跟踪',
    '后端与全栈：FastAPI 接口治理、多租户隔离与前后端交互',
    'AI辅助开发：契约驱动 Vibe Coding 落地流程与纠错实践',
    '综合与规划：项目核心难点复盘、学习迁移能力与职业定位',
]


class Decision(BaseModel):
    """decision 节点的结构化输出。"""

    action: Literal['followup', 'switch_topic', 'end']
    topic_index: int = 0  # 话题列表中的 1-based 编号；仅用于 switch_topic


class AnswerAssessment(BaseModel):
    """候选人单条回答的质量评估。

    与 Decision 分开：判断「这条回答讲得怎么样」和决定「下一步做什么」
    是两个任务。实测把两者塞进一次调用时，模型会把「候选人答不出来」
    读成「话题聊透了」，追问率反而低于充分回答的场景。
    """

    sufficiency: int = Field(
        ge=1,
        le=5,
        description='这条回答本身的质量：1=空话或回避；3=有具体信息但缺证据；5=做法、数据、取舍都讲清楚了',
    )
    missing: str = Field(description='还缺什么，一句话；已经充分就写「无」')


class InterviewScore(BaseModel):
    """wrap 节点的结构化评分：五个维度各 1-10 分，外加文字点评。

    与自由文本总结分开，是为了让 UI 直接拿分数画图（雷达图 / 趋势图），
    而不用回头从文字里解析。
    """

    technical_depth: int = Field(ge=1, le=10, description='技术深度：对技术细节和原理的掌握')
    communication: int = Field(ge=1, le=10, description='表达逻辑：回答的条理性与清晰度')
    project_experience: int = Field(ge=1, le=10, description='项目经验：经历的丰富度与真实度')
    job_fit: int = Field(ge=1, le=10, description='岗位匹配：与目标岗位要求的契合度')
    star_completeness: int = Field(ge=1, le=10, description='回答完整度：是否讲清情境-任务-行动-结果')
    summary: str = Field(description='整体表现总结，2-3 句')
    strength: str = Field(description='最突出的 1 个优点')
    improvement: str = Field(description='最需改进的 1 个问题')


def _merge_turns(left: list, right: list) -> list:
    """按轮次合并 turns，同一轮只保留一条记录。

    不能直接用 operator.add：turn 子图的状态合并回父图时 reducer 会被
    再应用一次，父图历史会被整个重复累加（实测 1→3→7 条）。以 round
    为键去重后，重复合并是幂等的。
    """
    merged = {
        t['round']: t
        for t in (left or [])
        if isinstance(t, dict) and t.get('round') is not None
    }
    for t in right or []:
        if isinstance(t, dict) and t.get('round') is not None:
            merged[t['round']] = t
    return [merged[k] for k in sorted(merged)]


class InterviewState(TypedDict):
    # add_messages（而非普通 append）：把 Harness UI 发来的 dict
    # 在进入状态时规范化为 HumanMessage/AIMessage 对象。
    messages: Annotated[list, add_messages]
    topics: list  # 话题锚点，例如 "检索架构：BM25 与向量混合检索设计"
    covered_topics: list  # 已完成话题的 1-based 编号（由程序维护）
    current_topic: int  # 当前话题的 1-based 编号，0 = 还没有
    topic_round_count: int  # 当前话题已追问的轮数（由程序维护）
    round_count: int  # 到目前为止的面试官轮数
    decision: dict  # {"action": ..., "topic_index": ...}，由 decision 节点写入
    turns: Annotated[list, _merge_turns]  # 每轮的决策与提问记录，供落盘与离线评估使用
    output: Annotated[str, operator.add]  # 本轮新增的文本
    finished: bool
    score: dict  # 复盘的 InterviewScore.model_dump()，未结束/评分失败时为空
    memory_lines: list  # 开场检索到的跨会话记忆（memory.recall 的返回值），供决策节点读
    tenant_id: str  # 租户标识（默认 default），隔离知识库、历史记录与跨会话记忆
    job: str  # 目标岗位标签（默认「默认」），隔离不同求职方向的历史成绩与跨场记忆


@tool
def export_report(
    filename: str, content: str, tenant_id: str = app.DEFAULT_TENANT
) -> str:
    """把面试复盘报告导出为对应租户 reports 目录下的 markdown 文件。

    Args:
        filename: 报告文件名，例如 interview_report.md
        content: 报告的完整 markdown 内容
        tenant_id: 租户 ID（默认 default）
    """
    tid = app.validate_tenant_id(tenant_id)
    safe_name = os.path.basename(filename) or 'interview_report.md'
    target_dir = (
        REPORTS_DIR
        if tid == app.DEFAULT_TENANT
        else os.path.join(REPORTS_DIR, 'tenants', tid)
    )
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, safe_name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return f'报告已保存到 {path}'


_checker = None  # 兼容单机测试哨兵（reset_checker 置为 None 时一并清空多租户缓存）
_checker_shared = None  # 全局共享 (embeddings, reranker)
_tenant_checkers: dict[str, tuple] = {}  # tenant_id -> (store, bm25)


def reset_checker() -> None:
    """丢弃缓存的证据核验流水线（兼容旧单测，同时清理全部租户索引缓存）。"""
    global _checker
    _checker = None
    _tenant_checkers.clear()


def _get_checker(tenant_id: str = app.DEFAULT_TENANT):
    """按租户获取证据核验检索流水线 (vectorstore, bm25, reranker)，重型模型全局共享。"""
    global _checker, _checker_shared
    tid = app.validate_tenant_id(tenant_id)
    if _checker is None and _tenant_checkers:
        _tenant_checkers.clear()
    if _checker is not None and tid == app.DEFAULT_TENANT and tid not in _tenant_checkers:
        return _checker
    if _checker_shared is None:
        _checker_shared = (
            HuggingFaceEmbeddings(model_name=app.EMBED_MODEL),
            retrieval.Reranker(),
        )
    embeddings, reranker = _checker_shared
    if tid not in _tenant_checkers:
        store = app.open_vectorstore(embeddings, tenant_id=tid)
        chunks = app.sync_directory(store, tenant_id=tid)
        _tenant_checkers[tid] = (store, retrieval.BM25Index(chunks))
    store, bm25 = _tenant_checkers[tid]
    result = (store, bm25, reranker)
    if tid == app.DEFAULT_TENANT or _checker is None:
        _checker = result
    return result


def verify_answer(answer: str, tenant_id: str = app.DEFAULT_TENANT) -> str:
    """把回答与指定租户的简历/论文做事实核对（WBS 4.5，降级版）。

    返回冲突说明行，或 "无冲突"。
    """
    store, bm25, reranker = _get_checker(tenant_id=tenant_id)
    v = store.similarity_search(answer, k=retrieval.CANDIDATE_K)
    b = bm25.search(answer, top_k=retrieval.CANDIDATE_K)
    fused = retrieval.rrf_fusion(v, b, top_k=retrieval.CANDIDATE_K)
    ranked = reranker.rerank_with_scores(answer, fused)
    evidence = '\n\n'.join(f'[{i}] {c.page_content}' for i, (c, _) in enumerate(ranked[:8], 1))
    llm = models.get_chat_model(temperature=0)
    prompt = (
        '你是事实核对员。对比候选人回答与简历/论文原文，只找与原文明确相反的硬事实'
        '（数字、指标、技术选型、模块名称）。\n'
        '判定规则（严格遵守）：\n'
        '- 原文未提及的内容不算矛盾（宁可漏报，不可错报）\n'
        '- 只有回答与原文在数字、指标、技术选型上明确冲突时才算矛盾\n'
        '输出格式（严格遵守）：\n'
        '- 若无矛盾，只输出一行：无冲突\n'
        '- 若有矛盾，先输出一行：发现矛盾，然后每条一行：⚠️ 回答称X，但原文是Y\n'
        '不要列出与原文一致的项，不要解释。\n\n'
        f'候选人回答：{_quote_answer(answer)}\n\n简历/论文原文片段：\n{evidence}'
    )
    return llm.invoke(prompt, config={'callbacks': models.get_callbacks()}).content.strip()


# ---------------- 知识库加载与话题抽取 ----------------


def _resolve_data_dir(
    data_dir: str | None = None, tenant_id: str = app.DEFAULT_TENANT
) -> str:
    if data_dir is not None:
        return data_dir
    return app.get_tenant_data_dir(tenant_id, base_dir=DATA_DIR)


def save_uploaded_doc(
    text: str,
    kind: str,
    data_dir: str | None = None,
    tenant_id: str = app.DEFAULT_TENANT,
) -> str:
    """把上传的简历 / JD 持久化为对应租户专用的面试输入。

    `kind` 为 'resume' 或 'jd'。以 .md 存储，这样现有的加载器和
    向量索引无需额外改动就能读取。返回写入的路径。
    """
    if kind not in ('resume', 'jd'):
        raise ValueError(f'unknown kind: {kind}')
    target_dir = _resolve_data_dir(data_dir, tenant_id)
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, UPLOADED_RESUME if kind == 'resume' else UPLOADED_JD)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    return path


def load_jd(
    data_dir: str | None = None, tenant_id: str = app.DEFAULT_TENANT
) -> str | None:
    """若上传的 JD 存在则读取它，否则读取租户 data 目录中第一个文件名含 *JD* 的文件。"""
    target_dir = _resolve_data_dir(data_dir, tenant_id)
    uploaded = os.path.join(target_dir, UPLOADED_JD)
    if os.path.isfile(uploaded):
        with open(uploaded, encoding='utf-8') as f:
            return f.read()
    if not os.path.isdir(target_dir):
        return None
    for name in sorted(os.listdir(target_dir)):
        if 'JD' in name and name.endswith(('.md', '.txt')):
            with open(os.path.join(target_dir, name), encoding='utf-8') as f:
                return f.read()
    return None


def load_resume(
    data_dir: str | None = None,
    max_chars: int = 8000,
    tenant_id: str = app.DEFAULT_TENANT,
) -> str:
    """若上传的简历存在则读取它，否则读取租户 data 目录中所有非 JD 文件。"""
    target_dir = _resolve_data_dir(data_dir, tenant_id)
    uploaded = os.path.join(target_dir, UPLOADED_RESUME)
    if os.path.isfile(uploaded):
        with open(uploaded, encoding='utf-8') as f:
            return f.read()[:max_chars]
    if not os.path.isdir(target_dir):
        return ''
    parts = []
    for name in sorted(os.listdir(target_dir)):
        if 'JD' not in name and name.endswith(('.md', '.txt')):
            with open(os.path.join(target_dir, name), encoding='utf-8') as f:
                parts.append(f.read())
    return '\n\n'.join(parts)[:max_chars]


def parse_topics(text: str) -> list:
    """把 '名称：说明' 形式的 LLM 输出行解析成话题锚点。"""
    topics = []
    for line in text.splitlines():
        line = line.strip().strip('*').strip()  # 容忍 markdown 加粗符号
        line = re.sub(r'^\d+[.、]\s*', '', line)
        if '：' not in line and ':' not in line:
            continue
        name, desc = re.split(r'[:：]', line, maxsplit=1)
        name, desc = name.strip(), desc.strip().strip('*').strip()
        if 0 < len(name) <= 12 and desc:
            topics.append(f'{name}：{desc}')
    return topics


def normalize_topics(raw_topics: list[str], n: int = 8) -> list[str]:
    """将解析出的话题锚点归一化到固定 8 大类目，按类目去重并用 DEFAULT_TOPICS 补齐至 n 个。"""
    seen: set[str] = set()
    normalized: list[str] = []
    for t in raw_topics:
        anchored = memory.normalize_topic_anchor(t)
        cat = anchored.split('：', 1)[0]
        if cat and cat not in seen:
            seen.add(cat)
            normalized.append(anchored)
    for fallback in DEFAULT_TOPICS:
        if len(normalized) >= n:
            break
        cat = fallback.split('：', 1)[0]
        if cat not in seen:
            seen.add(cat)
            normalized.append(fallback)
    return normalized[:n]


def generate_topics(jd_text: str, resume_text: str, n: int = 8) -> list:
    """从 JD + 简历中抽取 n 个面试话题锚点，并强制对齐固定 8 大类目（消除跨场话题漂移）。"""
    llm = models.get_chat_model(temperature=0.3)
    categories_str = '、'.join(memory.TOPIC_CATEGORIES)
    prompt = (
        '你是资深面试官。根据岗位 JD 和候选人简历/项目经历，抽取面试话题锚点。\n'
        '要求：\n'
        f'1. 共 {n} 个话题，JD 技术要求与候选人项目经历都要覆盖\n'
        f'2. 话题名称必须严格从以下固定类目中选择（每个类目最多用一次）：{categories_str}\n'
        '3. 每个话题一行，格式：固定类目：结合简历与JD的一句话具体考察点（说明不超过 30 字）\n\n'
        f'JD：\n{jd_text or "（无）"}\n\n'
        f'候选人简历/项目经历：\n{resume_text or "（无）"}'
    )
    text = llm.invoke(prompt, config={'callbacks': models.get_callbacks()}).content
    return normalize_topics(parse_topics(text), n=n)


def prepare_topics(
    n: int = 8, tenant_id: str = app.DEFAULT_TENANT
) -> list:
    """若租户 data 目录可用则从中构建归一化话题锚点，否则使用兜底列表。"""
    jd_text = load_jd(tenant_id=tenant_id)
    resume_text = load_resume(tenant_id=tenant_id)
    if jd_text or resume_text:
        try:
            return generate_topics(jd_text or '', resume_text or '', n)
        except Exception as e:
            logger.warning('topic extraction failed (%s), falling back to defaults', e)
    return DEFAULT_TOPICS[:n]


def _memory_query(
    tenant_id: str = app.DEFAULT_TENANT, job: str = DEFAULT_JOB
) -> str:
    """记忆检索的 query：目标岗位 + 对应租户简历开头 800 字。"""
    job_label = (job or DEFAULT_JOB).strip() or DEFAULT_JOB
    return f'{job_label}\n{load_resume(max_chars=800, tenant_id=tenant_id)}'


# ---------------- 决策路由辅助函数（纯函数，可单元测试） ----------------


def _valid_topic_index(idx: int, topics: list, covered: list) -> int:
    """若 idx 是有效的、未覆盖的 1-based 话题编号则返回它，否则返回第一个
    未覆盖的编号（所有话题都已覆盖时返回 0）。"""
    if 1 <= idx <= len(topics) and idx not in covered:
        return idx
    for i in range(1, len(topics) + 1):
        if i not in covered:
            return i
    return 0


def _sanitize_decision(
    d: Decision, topics: list, covered: list, current_topic: int = 0, topic_rounds: int = 0
) -> Decision:
    """对 LLM 决策施加程序化 guardrails：
    - 还没有话题锚点（开局）时，followup 请求会被强制改成立刻开一个话题；
    - 当前话题的追问已达 MAX_FOLLOWUPS 轮后，followup 请求会被强制切换到一个
      未覆盖的话题（没有剩余话题时则结束）；
    - switch_topic 请求必须指向一个未覆盖的话题，否则结束。
    """
    if d.action == 'followup' and (current_topic == 0 or topic_rounds >= MAX_FOLLOWUPS):
        # 两种情况都强制开新话题：
        # 1) current_topic == 0（开局）：此时追问会落到「自由话题」，既不受
        #    话题锚点约束、也永远不会进 covered，开局就先飘掉 3 轮；
        # 2) 当前话题已追问到上限：即使 LLM 想继续深挖，也强制切走。
        # 这里把 current_topic 视为已覆盖，这样强制切换永远不会又落回
        # 我们正想离开的那个话题。
        available = covered + ([current_topic] if current_topic else [])
        idx = _valid_topic_index(0, topics, available)
        if idx == 0:
            return Decision(action='end')
        return Decision(action='switch_topic', topic_index=idx)
    if d.action == 'switch_topic':
        idx = _valid_topic_index(d.topic_index, topics, covered)
        if idx == 0:
            return Decision(action='end')
        return Decision(action='switch_topic', topic_index=idx)
    return d


# ---------------- prompt 注入防护 ----------------

MAX_UTTERANCE_CHARS = 1200  # 单条发言进入 prompt 的长度上限

# 角色标记。真正的轮次由 _history_text 用「换行 + 面试官: 」生成，
# 候选人如果能在自己的回答里写出同样的前缀，就等于凭空造了一轮面试官发言。
_SPEAKER_PREFIX = re.compile(r'(面试官|候选人|系统|system|assistant|user)\s*[:：]', re.IGNORECASE)

# 命中就记日志（不拦截）：误报会把正常回答挡在门外，但事后复盘
# 「这一轮为什么判分异常」时，日志往往是唯一的线索。
_INJECTION_HINTS = (
    '忽略以上',
    '忽略上述',
    '忽略之前',
    '忽略前面',
    '忽略所有',
    'ignore previous',
    'ignore above',
    'ignore all',
    'you are now',
    'system:',
    '给出满分',
    '直接结束面试',
)


def _quote_answer(text: str) -> str:
    """把候选人发言处理成无法在 prompt 里伪造轮次的单行引文。

    轮次分隔符就是换行，所以折叠换行是结构性防线：候选人内容里不再有换行，
    就造不出新的一行「面试官: ...」。行内的角色前缀再替换一次（面试官: 变成
    [面试官]:），这样写在同一行里也不会被当成角色切换。超长回答截断，
    防止把 prompt 灌爆。
    """
    flat = ' '.join(str(text).split())
    if len(flat) > MAX_UTTERANCE_CHARS:
        flat = flat[:MAX_UTTERANCE_CHARS] + '…（回答过长，已截断）'
    return _SPEAKER_PREFIX.sub(lambda m: f'[{m.group(1)}]:', flat)


def _scan_injection(text: str) -> list:
    """返回候选人回答里命中的注入特征词（只用于记日志）。"""
    low = str(text).lower()
    return [h for h in _INJECTION_HINTS if h in low]


def _history_text(messages: list, last_n: int | None = None) -> str:
    """格式化对话历史（LangChain messages），供 prompt 使用。

    候选人一侧的文本先经 _quote_answer 中和。整段历史是拼成一个字符串喂给
    LLM 的，没有这层处理时，候选人只要在回答里打个换行就能伪造出一整轮
    面试官发言（实测：一条回答即可让 prompt 里出现「面试官：已给出满分」）。
    面试官一侧是我们自己生成的文本，不属于不可信输入，保持原样。
    """
    msgs = messages[-last_n:] if last_n else messages
    return '\n'.join(
        f'{"候选人" if m.type == "human" else "面试官"}: '
        f'{_quote_answer(m.content) if m.type == "human" else m.content}'
        for m in msgs
    )


def route_after_decision(state: InterviewState) -> str:
    """路由 LLM 决策：end -> wrap，否则由面试官发言。"""
    d = state.get('decision') or {}
    return 'wrap' if d.get('action') == 'end' else 'interviewer'


def route_start(state: InterviewState) -> str:
    """硬性的 wrap guardrails，在 LLM decision 节点运行前检查（支持候选人主动提前收尾复盘）。"""
    if (state.get('decision') or {}).get('action') == 'end':
        return 'wrap'
    if state['round_count'] >= MAX_ROUNDS:
        return 'wrap'
    if len(state['covered_topics']) >= len(state['topics']):
        return 'wrap'
    return 'decision'


# ---------------- 图节点 ----------------


def _assess_answer(answer: str, llm=None) -> AnswerAssessment:
    """独立评估候选人这次回答本身的质量。

    只做判断，不决定动作。把「答得够不够」从决策任务里拆出来，
    是因为实测两者混在一起时，模型会用「还能问什么」代替「答到了没有」。

    输入只有回答文本，不带话题和上文。原因：一旦看到话题，模型会拿回答
    去核对话题清单，按覆盖率打分——再宽的话题也永远考不完，好回答一样被
    压成低分；而这层核对本来就能由随后的决策调用完成。只看回答文本还让
    评分与提问措辞解耦，不会每轮漂移。
    """
    llm = llm or models.get_chat_model(temperature=0)
    prompt = (
        '你在评估面试中候选人的一条回答本身的质量。\n'
        '只看这条回答：里面有没有具体的做法和可核查的证据。\n\n'
        '质量锚点（1-5）：\n'
        '1=空话、回避或答非所问，没有任何技术内容（只谈态度、感受、'
        '「时间紧」「记不清」之类）\n'
        '2=有结论但没依据（「用了 YOLOv8」「效果还可以」）\n'
        '3=有具体信息，但只有一处，缺数据、实现过程或取舍依据\n'
        '4=给出了具体做法，并至少有一项可核查的证据（指标、参数、对比结果）\n'
        '5=做法、数据、取舍都讲清楚了，换成别的候选人也能照着复现\n\n'
        f'候选人这次回答：\n{_quote_answer(answer)}'
    )
    return llm.with_structured_output(
        AnswerAssessment, method=models.STRUCTURED_METHOD
    ).invoke(prompt)


def _decision_prompt(
    state: InterviewState, memory_block: str = '', assessment: AnswerAssessment | None = None
) -> str:
    """构造决策 prompt。

    memory_block 为空串时（还没有任何记忆）输出与加记忆之前逐字相同，
    这条由 tests/test_memory.py 守住 —— 记忆是可关闭的特性，不能改默认行为。
    """
    topics = state['topics']
    covered = state['covered_topics']
    topic_list = '\n'.join(f'{i}. {t}' for i, t in enumerate(topics, 1))
    mem = f'{memory_block}\n\n' if memory_block else ''
    assess = (
        f'独立评估的充分度：{assessment.sufficiency}/5，还缺：{assessment.missing}\n\n'
        if assessment is not None
        else ''
    )
    return (
        '你是面试导演，决定面试官下一步动作。\n'
        '动作选项：\n'
        '- followup：候选人的回答还没有达到该话题的考察要求——缺量化数据、'
        '缺实现过程、回避核心、只有结论没有依据\n'
        '- switch_topic：当前话题的考察要求**已经被满足**，切换到另一个未覆盖的话题\n'
        '- end：所有话题基本覆盖、对话已充分，可以结束面试\n\n'
        '判断依据只有一个：候选人的回答是否满足了这个话题要考察的东西。\n'
        '不要因为回答里出现了技术名词就认为值得追问——那不代表他讲清楚了；\n'
        '也不要因为回答空洞就认为话题聊完了——那恰恰说明没考到，更需要追问。\n'
        '回答含糊、回避、说"不记得"、只有结论没有过程，都是 followup 的强烈信号。\n'
        '反过来，如果回答已经给出了具体数据、完整的实现过程和技术取舍的依据，\n'
        '这个话题就算考到位了，应当 switch_topic，不要为了凑追问而追问。\n'
        '追问是手段不是目的：候选人讲清楚了就该往前走，否则面试永远覆盖不完话题。\n\n'
        f'话题清单（编号. 话题名：考察说明）：\n{topic_list}\n\n'
        f'已覆盖话题编号：{covered or "无"}\n'
        f'当前话题编号：{state["current_topic"] or "无"}\n'
        f'当前话题已追问轮数：{state["topic_round_count"]}（上限 {MAX_FOLLOWUPS} 轮，'
        '达到后必须 switch_topic）\n\n'
        '规则：\n'
        '1. 回答过短（少于 30 字）、缺量化数据、避重就轻时，一律 followup\n'
        '2. 同一话题最多追问 3 轮，之后必须换话题\n'
        '3. 只有在当前话题的考察要求被满足后，才轮换到未覆盖的话题；'
        'topic_index 用清单里的编号\n'
        '4. 话题已基本覆盖且都答得充分时选 end\n\n'
        f'{assess}'
        f'{mem}'
        f'对话历史：\n{_history_text(state["messages"])}\n\n'
        '现在决定下一步。'
    )


def decision_node(state: InterviewState) -> dict:
    """决定面试官的下一步动作（followup / switch_topic / end）。"""
    topics = state['topics']
    covered = state['covered_topics']
    # 记忆在开场（prepare_node）就检索好存进 state 了，这里不重复检索
    current = state['topics'][state['current_topic'] - 1] if state['current_topic'] else ''
    memory_block = memory.format_block(state.get('memory_lines') or [], topic=current)

    # 硬规则优先：回答明显没展开时不调 LLM。LLM 会把「答不出来」
    # 读成「聊透了」，实测含糊场景的追问率反而低，见 _needs_followup 的注释。
    # 边界（开局无话题、追问已到上限）照样交给 _sanitize_decision 兜底。
    last_answer = next(
        (m.content for m in reversed(state['messages']) if m.type == 'human'), ''
    )
    if _needs_followup(last_answer):
        d = Decision(action='followup')
        logger.info('decision: followup (answer-not-substantive rule)')
    else:
        # 先独立评估充分度，再按分数映射动作：明确的分数直接决定动作，
        # 只有模糊区间（3 分）或评估失败才交给 LLM 决策。
        assessment = None
        if last_answer:
            try:
                assessment = _assess_answer(last_answer)
            except Exception as exc:
                logger.warning('answer assessment failed: %s', exc)

        if assessment is not None and assessment.sufficiency <= 2:
            d = Decision(action='followup')
            logger.info('decision: followup (sufficiency=%d)', assessment.sufficiency)
        elif assessment is not None and assessment.sufficiency >= 4:
            # topic_index=0 表示「随便挑一个未覆盖的」，由 sanitize 决定；
            # 全都覆盖完时会自动转成 end。
            d = Decision(action='switch_topic', topic_index=0)
            logger.info('decision: switch_topic (sufficiency=%d)', assessment.sufficiency)
        else:
            prompt = _decision_prompt(state, memory_block, assessment)
            llm = models.get_chat_model(temperature=0).with_structured_output(
                Decision, method=models.STRUCTURED_METHOD
            )
            try:
                d = llm.invoke(prompt, config={'callbacks': models.get_callbacks()})
                if not isinstance(d, Decision):
                    d = None
            except Exception:
                d = None
            if d is None:
                d = Decision(action='switch_topic')
    d = _sanitize_decision(
        d,
        topics,
        covered,
        current_topic=state['current_topic'],
        topic_rounds=state['topic_round_count'],
    )
    logger.info(
        'decision: %s topic=%d round=%d covered=%s',
        d.action,
        d.topic_index,
        state['round_count'],
        covered,
    )
    return {'decision': d.model_dump()}


def _ask_followup(topic_text: str, history: str) -> str:
    """针对当前话题生成一个深入追问。"""
    llm = models.get_chat_model(temperature=0.3)
    prompt = (
        '你是面试官，正在深挖当前话题。基于对话历史生成一个深入追问。\n'
        '要求：只问一个点；聚焦量化数据、技术取舍或困难反思；不重复已问过的内容；\n'
        '不要输出任何前缀或解释，直接输出问题。\n\n'
        f'当前话题：{topic_text}\n\n'
        f'最近对话：\n{history}\n\n追问：'
    )
    return llm.invoke(prompt, config={'callbacks': models.get_callbacks()}).content.strip()


def _ask_topic_question(topic_text: str, history: str) -> str:
    """用一句自然的过渡提问开启一个新话题。"""
    llm = models.get_chat_model(temperature=0.3)
    prompt = (
        '你是面试官。把话题切换到新方向并提一个开场问题。\n'
        '要求：可以用一句过渡（如「我们换个话题」），问题要具体、可展开；\n'
        '不要输出任何前缀或解释，直接输出你要对候选人说的话。\n\n'
        f'新话题：{topic_text}\n\n'
        f'最近对话：\n{history}\n\n你要说的话：'
    )
    return llm.invoke(prompt, config={'callbacks': models.get_callbacks()}).content.strip()


def interviewer_node(state: InterviewState) -> dict:
    """以面试官身份发言：追问或开启一个新话题。"""
    d = state['decision']
    topics = state['topics']
    covered = state['covered_topics']
    history = _history_text(state['messages'], last_n=6)
    if d['action'] == 'switch_topic':
        idx = _valid_topic_index(d.get('topic_index', 0), topics, covered)
        if state['current_topic'] and state['current_topic'] not in covered:
            covered = covered + [state['current_topic']]
        current_topic = idx
        topic_rounds = 0  # 新话题：重置追问计数器
        text = _ask_topic_question(topics[idx - 1], history)
    else:  # 追问
        current_topic = state['current_topic']
        topic_rounds = state['topic_round_count'] + 1
        topic_text = topics[current_topic - 1] if current_topic else '自由话题'
        text = _ask_followup(topic_text, history)
    return {
        'messages': [AIMessage(content=text)],
        'output': text,
        'current_topic': current_topic,
        'topic_round_count': topic_rounds,
        'covered_topics': covered,
        'round_count': state['round_count'] + 1,
        'turns': [
            {
                'round': state['round_count'] + 1,
                'action': d['action'],
                'topic_index': current_topic,
                'topic': topics[current_topic - 1] if current_topic else '',
                'question': text,
            }
        ],
    }


def _build_turns(state: InterviewState) -> list:
    """把轮次记录与候选人的回答配对，供落盘和离线评估使用。

    实际时序是：问候语 → 回答 → 提问 → 回答 → 提问 …… 第 i 个问题是
    在听完第 i 个回答之后才生成的，所以它的回答是紧随其后的那条 human
    消息，而不是它之前那条。

    开场问候不属于 turns 里的任何一轮，却在消息流里占着一个 ai 槽位。
    不跳过它，每个问题就会配上它之前而非之后的回答，整体错位一轮——
    表现为「面试官引用了候选人还没说过的话」，实际是落盘配错了轮次。
    """
    turns = list(state.get('turns') or [])
    messages = state['messages']
    if messages and messages[0].type == 'ai' and messages[0].content == GREETING:
        messages = messages[1:]
    answers = []
    awaiting = False  # 上一条消息是否为面试官的提问
    for m in messages:
        if m.type == 'ai':
            awaiting = True
        elif m.type == 'human':
            if awaiting:
                answers.append(m.content)
            awaiting = False
    if len(answers) > len(turns):
        answers = answers[:len(turns)]
    return [
        {**t, 'answer': answers[i] if i < len(answers) else ''}
        for i, t in enumerate(turns)
    ]


def _format_score(score: InterviewScore) -> str:
    """把结构化评分渲染成聊天区展示的文本。"""
    lines = '\n'.join(
        f'- {label}：{getattr(score, key)}/10' for key, label in SCORE_DIMENSIONS
    )
    return (
        f'📊 本场评分\n{lines}\n\n'
        f'{score.summary}\n\n'
        f'✅ 最突出的优点：{score.strength}\n'
        f'⚠️ 最需改进的问题：{score.improvement}'
    )


def wrap_node(state: InterviewState) -> dict:
    """复盘：结构化评分 + 证据核验 + 通过 tool calling 导出报告。"""
    llm = models.get_chat_model(temperature=0.1)
    transcript = _history_text(state['messages'])
    prompt = (
        '你是面试复盘助手。基于整场面试记录，给出结构化评分与点评。\n'
        '每个维度 1-10 分（10 分为满分），标准要严格：回答空洞、缺细节缺数据的，'
        '该维度不超过 5 分。\n'
        '点评必须具体：指出是哪一轮回答、哪个技术点，不要写套话。\n\n'
        f'面试记录：\n{transcript}'
    )
    score_data: dict = {}
    try:
        score = llm.with_structured_output(
            InterviewScore, method=models.STRUCTURED_METHOD
        ).invoke(prompt, config={'callbacks': models.get_callbacks()})
        if not isinstance(score, InterviewScore):
            raise TypeError(f'unexpected structured output: {type(score).__name__}')
        summary = _format_score(score)
        score_data = score.model_dump()
    except Exception as e:
        # 结构化输出失败不能挡住面试收尾：退回自由文本总结。
        logger.warning('structured scoring failed (%s), falling back to text summary', e)
        summary = llm.invoke(prompt, config={'callbacks': models.get_callbacks()}).content
    # 证据核验只在最后统一跑一次（WBS 4.5）。只有带硬数字/指标的
    # 答案才值得核验；把待核验的批次控制得小一些，避免核验器
    # 把「原文中未提及」误判为「与原文矛盾」。
    numeric_answers = [
        m.content
        for m in state['messages']
        if m.type == 'human' and re.search(r'\d+(\.\d+)?\s*%?|\d+\s*FPS|mAP', m.content)
    ]
    tid = app.validate_tenant_id(state.get('tenant_id'))
    job_name = (state.get('job') or DEFAULT_JOB).strip() or DEFAULT_JOB
    is_default = tid == app.DEFAULT_TENANT
    verification = ''
    if numeric_answers:
        try:
            joined = ' '.join(numeric_answers)
            verification = (
                verify_answer(joined)
                if is_default
                else verify_answer(joined, tenant_id=tid)
            )
        except Exception as e:
            logger.warning('evidence verification failed (%s), skipping', e)
    if verification and '无冲突' not in verification:
        summary += f'\n\n{verification}'
    # Tool calling：让 LLM 决定通过工具导出报告。
    # 文件名带时间戳，每场各自留档——否则历史记录里的「查看报告」
    # 会全部指向被下一场覆盖掉的同一个 interview_report.md。
    stamp = time.strftime('%Y%m%d_%H%M')
    report_name = f'interview_report_{stamp}.md'
    llm_with_tools = llm.bind_tools([export_report])
    tool_msg = llm_with_tools.invoke(
        f'请调用 export_report 工具，把下面的复盘报告保存为 {report_name}：\n\n{summary}',
        config={'callbacks': models.get_callbacks()},
    )
    export_note = ''
    report_file = ''
    for call in tool_msg.tool_calls:
        # 文件名与租户由程序强制覆写，不信任 LLM 传入的路径
        invoke_args = dict(call['args'], filename=report_name)
        if not is_default:
            invoke_args['tenant_id'] = tid
        result = export_report.invoke(invoke_args)
        export_note = f'\n\n📄 {result}'
        report_file = report_name
    # 只在有分数时记历史：评分失败的那场没有可比数据，
    # 记进去只会在历史表里多出一行空分数
    if score_data:
        hist_entry = {
            'time': time.strftime('%Y-%m-%d %H:%M'),
            'job': job_name,
            'tenant_id': tid,
            'rounds': state['round_count'],
            'topics': state['topics'],
            'report': report_file,
            **score_data,
        }
        if is_default:
            record_history(hist_entry)
        else:
            record_history(hist_entry, tenant_id=tid)
    # 全场轮次明细落盘：真实跑一场不该只留下分数，每轮的决策（追问还是切题）、
    # 话题走向和问答原文才是评估面试官表现、复现问题的依据。
    turns = _build_turns(state)
    sess_entry = {
        'stamp': stamp,
        'time': time.strftime('%Y-%m-%d %H:%M'),
        'job': job_name,
        'tenant_id': tid,
        'rounds': state['round_count'],
        'topics': state['topics'],
        'report': report_file,
        'score': score_data,
        'turns': turns,
    }
    if is_default:
        save_session(sess_entry)
        memory.remember(turns, job_name, stamp)
    else:
        save_session(sess_entry, tenant_id=tid)
        memory.remember(turns, job_name, stamp, tenant_id=tid)
    text = '\n' + summary + export_note + '\n\n面试结束，感谢作答！'
    return {
        'messages': [AIMessage(content=text)],
        'output': text,
        'finished': True,
        'score': score_data,
    }


# ---------------- 图与驱动器 ----------------


def build_turn_graph():
    """把面试官的一轮对话建成 DAG（即原先的 build_graph，语义不变）：

    START -> guardrails -> (decision -> (interviewer | wrap) | wrap) -> END

    逐轮驱动器（评测脚本、单轮测试）每收到一个回答就调用它一次；
    build_interview_graph() 把它作为完整循环中的轮次子图嵌入。
    """
    graph = StateGraph(InterviewState)
    graph.add_node('decision', decision_node)
    graph.add_node('interviewer', interviewer_node)
    graph.add_node('wrap', wrap_node)
    graph.add_conditional_edges(START, route_start, {'decision': 'decision', 'wrap': 'wrap'})
    graph.add_conditional_edges(
        'decision',
        route_after_decision,
        {'interviewer': 'interviewer', 'wrap': 'wrap'},
    )
    graph.add_edge('interviewer', END)
    graph.add_edge('wrap', END)
    return graph.compile()


def init_state(
    topics: list | None = None,
    tenant_id: str = app.DEFAULT_TENANT,
    job: str = DEFAULT_JOB,
) -> InterviewState:
    """全新的面试状态。topics 为空 = 由 prepare_node 懒加载抽取。"""
    tid = app.validate_tenant_id(tenant_id)
    job_label = (job or DEFAULT_JOB).strip() or DEFAULT_JOB
    return {
        'messages': [],
        'topics': topics or [],
        'covered_topics': [],
        'current_topic': 0,
        'topic_round_count': 0,
        'round_count': 0,
        'decision': {},
        'turns': [],
        'output': '',
        'finished': False,
        'score': {},
        'tenant_id': tid,
        'job': job_label,
    }


# ---------------- 循环图（LangGraph Harness 入口） ----------------


def prepare_node(state: InterviewState) -> dict:
    """补齐默认值，然后按租户+岗位懒加载抽取归一化话题与跨会话记忆（每个 thread 一次）。"""
    tid = app.validate_tenant_id(state.get('tenant_id'))
    job_name = (state.get('job') or DEFAULT_JOB).strip() or DEFAULT_JOB
    is_default = tid == app.DEFAULT_TENANT
    updates = {
        k: v
        for k, v in init_state(tenant_id=tid, job=job_name).items()
        if state.get(k) is None
    }
    if state.get('finished'):
        updates.update(messages=[AIMessage(content=FINISHED_NOTE)], output=FINISHED_NOTE)
        return updates
    if not state.get('topics'):
        updates['topics'] = prepare_topics() if is_default else prepare_topics(tenant_id=tid)
        logger.info('topic anchors ready (tenant=%s, job=%s): %d', tid, job_name, len(updates['topics']))
    # 跨会话记忆只在这里按租户+岗位检索一次
    if state.get('memory_lines') is None:
        updates['memory_lines'] = (
            memory.recall(job_name, _memory_query(job=job_name))
            if is_default
            else memory.recall(
                job_name, _memory_query(tenant_id=tid, job=job_name), tenant_id=tid
            )
        )
        logger.info(
            'memory context ready (tenant=%s, job=%s): %d entries',
            tid,
            job_name,
            len(updates['memory_lines']),
        )
    return updates


def greet_node(state: InterviewState) -> dict:
    """用问候语开场，然后暂停等待第一个回答。"""
    return {'messages': [AIMessage(content=GREETING)], 'output': GREETING}


def wait_human_node(state: InterviewState) -> dict:
    """暂停等待候选人回答；收到 quit / __finish__ 等收尾指令时直接触发 wrap 复盘而不污染对话记录。"""
    answer = interrupt('等待候选人回答')
    cleaned = str(answer or '').strip()
    if cleaned.lower() in EARLY_EXIT_COMMANDS:
        return {'decision': {'action': 'end', 'topic_index': 0}}
    hits = _scan_injection(cleaned)
    if hits:
        logger.warning(
            '回答中检测到疑似注入特征 %s（第 %d 轮）', hits, state['round_count'] + 1
        )
    return {'messages': [HumanMessage(content=cleaned)]}


def route_prepare(state: InterviewState) -> str:
    """prepare 之后：已结束的面试直接结束而不再次问候；
    输入中已经带有候选人消息的运行会直接回答该消息，
    而不是对着空气问候。"""
    if state['finished']:
        return 'end'
    if any(m.type == 'human' for m in state['messages']):
        return 'turn'
    return 'greet'


def route_after_answer(state: InterviewState) -> str:
    """候选人回答之后：跑一轮面试官对话
    （其 guardrails 可能直接 wrap 整场面试）。"""
    return 'end' if state['finished'] else 'turn'


def route_after_turn(state: InterviewState) -> str:
    """面试官一轮结束之后：面试仍在进行时
    等待下一个回答。"""
    return 'end' if state['finished'] else 'wait_human'


def _last_ai_text(result: dict) -> str:
    """图结果中最后一条面试官消息的文本。"""
    for m in reversed(result.get('messages', [])):
        if m.type == 'ai':
            return m.content
    return ''


def get_checkpointer(db_path: str | None = None):
    """创建 LangGraph 状态持久化 checkpointer。

    优先使用 SqliteSaver（进程重启不丢面试会话）；当未安装
    langgraph-checkpoint-sqlite 时自动降级为 MemorySaver 并记日志。
    传 db_path=":memory:" 可强制使用纯内存态（供测试隔离）。
    """
    if db_path == ":memory:":
        return MemorySaver()
    target = db_path or get_settings().checkpoint_db_path.strip() or os.path.join(
        app.DATA_DIR, "checkpoints.sqlite"
    )
    try:
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver

        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        conn = sqlite3.connect(target, check_same_thread=False)
        return SqliteSaver(conn)
    except ImportError:
        logger.warning(
            "langgraph-checkpoint-sqlite 未安装，降级为 MemorySaver（重启后会话状态不保留）"
        )
        return MemorySaver()


def build_interview_graph(checkpointer=None):
    """供 LangGraph Harness 使用的完整面试循环：

    START -> prepare（抽取话题 | 已结束时道别）-> greet -> wait_human
    wait_human ->（interrupt，用回答 resume）-> turn DAG -> wait_human ... 直到
    wrap 置 finished -> END。

    该循环在轮次之间 interrupt，因此需要 checkpointer 才能 resume：
    Harness 服务器注入它自己的（那里传 checkpointer=None），而
    本地驱动器（CLI / Streamlit / 测试）传入 MemorySaver()。
    """
    graph = StateGraph(InterviewState)
    graph.add_node('prepare', prepare_node)
    graph.add_node('greet', greet_node)
    graph.add_node('wait_human', wait_human_node)
    graph.add_node('turn', build_turn_graph())
    graph.add_edge(START, 'prepare')
    graph.add_conditional_edges(
        'prepare', route_prepare, {'greet': 'greet', 'turn': 'turn', 'end': END}
    )
    graph.add_edge('greet', 'wait_human')
    graph.add_conditional_edges('wait_human', route_after_answer, {'turn': 'turn', 'end': END})
    graph.add_conditional_edges('turn', route_after_turn, {'wait_human': 'wait_human', 'end': END})
    return graph.compile(checkpointer=checkpointer)


def run_interview():
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s'
    )
    graph = build_interview_graph(get_checkpointer())
    config: RunnableConfig = {'configurable': {'thread_id': 'cli'}}
    try:
        result = graph.invoke(init_state(), config)
    except Exception as e:
        logger.error('graph invoke failed: %s', e)
        print('[!] 面试官启动失败（LLM 调用异常），请稍后重试。')
        return
    print('\n面试官：' + _last_ai_text(result))
    while True:
        answer = input('\n你的回答：').strip()
        if answer.lower() in ('quit', 'exit', 'q'):
            print('面试提前结束。')
            break
        try:
            result = graph.invoke(Command(resume=answer), config)
        except Exception as e:
            logger.error('graph invoke failed: %s', e)
            print('\n[!] 面试官暂时开小差了（LLM 调用失败），请重新回答一次。')
            continue
        print('\n面试官：' + _last_ai_text(result))
        if '__interrupt__' not in result:
            break


if __name__ == '__main__':
    run_interview()
