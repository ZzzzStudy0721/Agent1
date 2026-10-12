"""单场真实面试的提问质量评估（离线）。

读 reports/sessions/ 下落盘的会话明细，逐轮用 LLM-as-judge 打分，
输出 Markdown 报告：决策分布 + 三维质量汇总 + 轮次明细。

与 eval_judge.py 的分工：那个跑的是脚本化回答池（可复现的方案基准，
用来对比改动前后），这个跑的是真实使用留下的数据（用来复盘
「实际用起来面试官表现如何」）。两者的 judge 是同一个。

决策分布是这份报告里最该先看的指标：追问占比为 0 意味着
决策路由没有在工作（2026-09 曾因 structured output 静默失败
整场零追问，当时只有这份分布能看出来）。

用法：
    python evaluation/eval_session.py                  # 评估最新一场
    python evaluation/eval_session.py <session.json>   # 评估指定场次
"""
import collections
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import history  # noqa: E402

from judge import evidence_is_grounded, judge_question, summarize  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))

ACTION_LABELS = {
    "followup": "追问（深挖当前话题）",
    "switch_topic": "换话题",
    "end": "结束",
}


def load_session(path: str | None) -> dict:
    """读取指定场次；path 为空时取 reports/sessions/ 下最新的一场。"""
    if path:
        with open(path, encoding="utf-8") as f:
            session = json.load(f)
        session.setdefault("file", os.path.basename(path))
        return session
    sessions = history.load_sessions()
    if not sessions:
        raise SystemExit(
            "reports/sessions/ 下没有会话文件。先跑一场面试（python agent.py "
            "或 Streamlit 界面），结束时会自动落盘。"
        )
    return sessions[-1]


def decision_stats(turns: list) -> collections.Counter:
    """统计每轮决策的动作分布。"""
    return collections.Counter(t.get("action") for t in turns)


def _history_before(turns: list, idx: int) -> str:
    """第 idx 轮之前已经发生的问答，作为 judge 判断语境用的上下文。"""
    lines = []
    for t in turns[:idx]:
        lines.append(f"面试官: {t.get('question', '')}")
        if t.get("answer"):
            lines.append(f"候选人: {t['answer']}")
    return "\n".join(lines) or "（面试开场，暂无对话）"


def evaluate(session: dict, llm=None) -> list:
    """对全场每一轮的提问逐条打分，返回 [(轮次记录, JudgeVerdict, 证据是否可回查)]。"""
    turns = session.get("turns") or []
    scored = []
    for i, t in enumerate(turns):
        question = t.get("question") or ""
        if not question:
            continue
        history = _history_before(turns, i)
        verdict = judge_question(t.get("topic", ""), history, question, llm=llm)
        grounded = evidence_is_grounded(verdict, history, question)
        scored.append((t, verdict, grounded))
        print(f"[judge] 轮 {t.get('round', i + 1)} "
              f"rel={verdict.relevance} spe={verdict.specificity} dep={verdict.depth}"
              f" 证据{'可回查' if grounded else '未在原文找到'}")
    return scored


def write_report(session: dict, scored: list, out_path: str | None = None) -> str:
    """把决策分布、质量汇总、轮次明细写成 Markdown 报告，返回文件路径。"""
    turns = session.get("turns") or []
    stats = decision_stats(turns)
    summary = summarize([v for _, v, _ in scored])
    grounded_n = sum(1 for _, _, g in scored if g)
    n = len(turns) or 1

    lines = [
        "# 单场面试评估报告",
        "",
        f"> 会话文件：{session.get('file', '?')}；面试时间：{session.get('time', '?')}；"
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 决策分布",
        "",
        f"本场共 {len(turns)} 轮。",
        "",
        "| 动作 | 次数 | 占比 |",
        "|---|---|---|",
    ]
    for action in ("followup", "switch_topic", "end"):
        c = stats.get(action, 0)
        lines.append(f"| {ACTION_LABELS[action]} | {c} | {c / n:.1%} |")

    followups = stats.get("followup", 0)
    lines += [
        "",
        (
            "> ⚠️ **本场一次追问都没有**，决策路由可能没有在工作"
            "（历史事故：structured output 静默失败时会退化成全场机械换话题）。"
            if followups == 0 else
            f"> 追问占比 {followups / n:.1%}；健康的表现是随候选人回答质量浮动 ——"
            "回答含糊时应显著升高。"
        ),
        "",
        "## 提问质量（LLM-as-judge）",
        "",
        "| 维度 | 均分 | 通过率（≥4 分） |",
        "|---|---|---|",
    ]
    for key, label in (
        ("relevance", "相关性"),
        ("specificity", "具体性"),
        ("depth", "深挖引导力"),
    ):
        lines.append(
            f"| {label} | {summary.get(f'{key}_mean', '—')} "
            f"| {summary.get(f'{key}_pass', '—')} |"
        )

    lines += [
        "",
        f"> 证据可回查：{grounded_n}/{len(scored)} 条打分的引文能在对话原文里原样找到。"
        "分数没法核对，引文可以——编造的引文会在这里暴露。",
        "",
        "## 轮次明细",
        "",
    ]
    for t, v, grounded in scored:
        lines.append(
            f"**轮 {t.get('round', '?')}** — {ACTION_LABELS.get(t.get('action'), '?')}"
            f"（话题：{t.get('topic', '')}）"
            f"  `rel={v.relevance} spe={v.specificity} dep={v.depth}`"
        )
        lines.append("")
        lines.append(f"- 问：{t.get('question', '')}")
        answer = (t.get("answer") or "").strip()
        lines.append(f"- 答：{answer or '（无回答）'}")
        lines.append(f"- 证据（{'可回查' if grounded else '❗未在原文找到'}）：{v.evidence}")
        lines.append(f"- judge 理由：{v.reason}")
        lines.append("")

    out_path = out_path or os.path.join(
        EVAL_DIR, f"session_report_{session.get('stamp', time.strftime('%Y%m%d_%H%M'))}.md"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    session = load_session(path)
    turns = session.get("turns") or []
    if not turns:
        raise SystemExit(
            f"{session.get('file', path)} 里没有轮次数据"
            "（该场可能是在落盘功能上线前跑的）。"
        )
    print(f"[i] 评估 {session.get('file')}：{len(turns)} 轮")
    scored = evaluate(session)
    out = write_report(session, scored)
    summary = summarize([v for _, v in scored])
    print(f"\n决策分布：{dict(decision_stats(turns))}")
    print(f"提问质量：{summary}")
    print(f"[i] 报告已写入 {out}")


if __name__ == "__main__":
    main()
