"""judge 与人工标注的一致性校准（LLM-as-judge 的可信度证明）。

流程：逐条展示面试官的问题和对话上下文 → 人工盲标三个维度 → 提交后
才显示 judge 的分数 → 标完全部条目后计算一致率与二次加权 Cohen's kappa。

盲标是校准成立的前提：先看到 judge 分数再打分会被锚定，算出来的
「一致率」只是复读 judge，证明不了 judge 是对的。

用法：
    python evaluation/judge_calibration.py                  # 用最新一场真实会话
    python evaluation/judge_calibration.py <session.json>   # 指定场次

标注结果存 evaluation/human_labels.json，中途退出再进来会跳过已标的条目。
"""
import json
import os
import sys
import time
from typing import Callable

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import history  # noqa: E402

from judge import judge_question  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
LABELS_PATH = os.path.join(EVAL_DIR, "human_labels.json")
REPORT_PATH = os.path.join(EVAL_DIR, "judge_calibration_report.md")

DIMENSIONS = ("relevance", "specificity", "depth")
DIM_LABELS = {"relevance": "相关性", "specificity": "具体性", "depth": "深挖引导力"}
SCALE_MIN, SCALE_MAX = 1, 5


# ---------- 纯计算部分（可单测，不碰 LLM） ----------


def quadratic_weighted_kappa(
    human: list[int], judge: list[int], k: int = 5
) -> float:
    """二次加权 Cohen's kappa（1-5 有序评分）。

    普通一致率会把「差 1 分」和「差 4 分」算成同样错，二次加权按差值
    平方惩罚，是 1-5 量表上的一致性的标准做法。
    完全一致返回 1.0，完全反向返回 -1.0，和随机水平相当返回 0.0。
    """
    if len(human) != len(judge):
        raise ValueError("human 和 judge 的样本数必须相同")
    n = len(human)
    if n == 0:
        raise ValueError("没有可计算的样本")

    # 混淆矩阵：O[i][j] = 人工打 i、judge 打 j 的次数（减到 0 基）
    observed = [[0] * k for _ in range(k)]
    for h, j in zip(human, judge):
        observed[h - SCALE_MIN][j - SCALE_MIN] += 1

    if k == 1:
        return 1.0
    weights = [
        [1 - ((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)]
        for i in range(k)
    ]

    po = sum(weights[i][j] * observed[i][j] for i in range(k) for j in range(k)) / n

    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    pe = (
        sum(weights[i][j] * row[i] * col[j] for i in range(k) for j in range(k))
        / (n * n)
    )

    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def _is_degenerate(human: list[int], judge: list[int]) -> bool:
    """双方都只给出同一个分数时，kappa 的期望一致度等于 1，公式没有定义。

    典型场景是整批评测样本质量都很高，两个人全打 5 分。此时算出来的
    1.0 或 0.0 都不代表一致性，必须标成 N/A，否则会被当成真结论。
    """
    return len(set(human)) == 1 and len(set(judge)) == 1


def agreement_stats(human: list[int], judge: list[int]) -> dict:
    """一个维度的一致率统计：完全一致、±1 容差一致、二次加权 kappa。"""
    n = len(human)
    if n == 0:
        raise ValueError("没有可计算的样本")
    exact = sum(1 for h, j in zip(human, judge) if h == j) / n
    within1 = sum(1 for h, j in zip(human, judge) if abs(h - j) <= 1) / n
    return {
        "n": n,
        "exact": round(exact, 3),
        "within1": round(within1, 3),
        "kappa": round(quadratic_weighted_kappa(human, judge), 3),
        "degenerate": _is_degenerate(human, judge),
    }


def summarize_calibration(labels: dict) -> dict:
    """按维度汇总人工标注与 judge 的一致性，外加把三维展平后的总体结果。

    标记为 training 的条目是练习样本，不计入一致性——否则「边看解释边标」
    会和「独立标」混在一起，把 kappa 抬高。
    """
    out = {}
    flat_human, flat_judge = [], []
    for dim in DIMENSIONS:
        human, judge = [], []
        for item in labels.values():
            if item.get("training"):
                continue
            h = item.get("human") or {}
            j = item.get("judge") or {}
            if dim in h and dim in j:
                human.append(h[dim])
                judge.append(j[dim])
        if not human:
            continue
        out[dim] = agreement_stats(human, judge)
        flat_human.extend(human)
        flat_judge.extend(judge)
    if flat_human:
        out["overall"] = agreement_stats(flat_human, flat_judge)
    return out


def disagreements(labels: dict, threshold: int = 2) -> list:
    """找出人工与 judge 差值 >= threshold 的条目，供逐条回看。"""
    rows = []
    for key, item in labels.items():
        if item.get("training"):
            continue
        for dim in DIMENSIONS:
            h = (item.get("human") or {}).get(dim)
            j = (item.get("judge") or {}).get(dim)
            if h is not None and j is not None and abs(h - j) >= threshold:
                rows.append(
                    {
                        "key": key,
                        "round": item.get("round"),
                        "dimension": dim,
                        "human": h,
                        "judge": j,
                        "question": item.get("question", ""),
                        "reason": (item.get("judge_detail") or {}).get("reason", ""),
                    }
                )
    return rows


def verdict_for(kappa: float) -> str:
    """按 kappa 给出结论档位。"""
    if kappa >= 0.8:
        return "高度一致：judge 可独立用于回归监控"
    if kappa >= 0.6:
        return "中等一致：judge 可用于看趋势，关键结论仍需人工抽查"
    return "一致性不足：rubric 锚点或示例需要重写后再校准"


# ---------- 数据加载 ----------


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
            "reports/sessions/ 下没有会话文件。先跑一场面试，结束时会自动落盘。"
        )
    return sessions[-1]


def mark_training(labels: dict, training_rounds: int) -> None:
    """给已存在的条目补打训练标记（轮次 <= training_rounds）。"""
    for item in labels.values():
        round_no = item.get("round")
        if round_no is not None and round_no <= training_rounds:
            item["training"] = True


def load_labels() -> dict:
    """读取已有标注；文件不存在时返回空结构。"""
    if not os.path.exists(LABELS_PATH):
        return {}
    with open(LABELS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("labels", {})


def save_labels(session_file: str, labels: dict) -> None:
    """落盘标注结果。"""
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"session": session_file, "updated": time.strftime("%Y-%m-%d %H:%M"), "labels": labels},
            f,
            ensure_ascii=False,
            indent=2,
        )


def history_before(turns: list, idx: int) -> str:
    """第 idx 轮之前的问答，作为标注者判断语境的上下文。"""
    lines = []
    for t in turns[:idx]:
        lines.append(f"面试官: {t.get('question', '')}")
        if t.get("answer"):
            lines.append(f"候选人: {t['answer']}")
    return "\n".join(lines) or "（面试开场，暂无对话）"


# ---------- 交互标注 ----------


def _read_score(dim: str, input_fn: Callable[[str], str]) -> int | str:
    """读一个 1-5 的整数；输入 q 退出、s 跳过。"""
    while True:
        raw = input_fn(
            f"  {DIM_LABELS[dim]} {SCALE_MIN}-{SCALE_MAX}（q=退出，s=跳过）: "
        ).strip().lower()
        if raw in ("q", "s"):
            return raw
        try:
            value = int(raw)
        except ValueError:
            print("    请输入 1-5 的整数")
            continue
        if SCALE_MIN <= value <= SCALE_MAX:
            return value
        print(f"    超出范围，请输入 {SCALE_MIN}-{SCALE_MAX}")


def annotate(
    session: dict,
    labels: dict,
    input_fn: Callable[[str], str] = input,
    judge_fn: Callable = judge_question,
    training_rounds: int = 0,
) -> dict:
    """逐条交互标注；返回更新后的 labels（原地更新）。

    盲标：先让人打分，提交后才调用 judge 并显示分数。
    training_rounds > 0 时，轮次 <= 该值的条目记为训练样本，不计入 kappa。
    """
    turns = session.get("turns") or []
    session_file = session.get("file", "?")
    for i, turn in enumerate(turns):
        key = str(turn.get("round", i + 1))
        if key in labels:
            continue
        question = (turn.get("question") or "").strip()
        if not question:
            continue
        topic = turn.get("topic", "")
        context = history_before(turns, i)

        print("\n" + "=" * 70)
        print(f"轮 {turn.get('round', i + 1)}  |  话题：{topic}")
        print("-" * 70)
        print("上下文（之前发生的问答）：")
        print(context)
        print("-" * 70)
        print(f"待评问题：{question}")
        print("-" * 70)
        print("先独立打分，提交后才会显示 judge 的分数（避免锚定）。")

        human = {}
        aborted = False
        for dim in DIMENSIONS:
            value = _read_score(dim, input_fn)
            if value == "q":
                aborted = True
                break
            if value == "s":
                break
            human[dim] = value
        if aborted:
            print("\n已退出，进度已保存。")
            save_labels(session_file, labels)
            return labels
        if len(human) != len(DIMENSIONS):
            print("  已跳过本条。")
            continue

        verdict = judge_fn(topic, context, question)
        print(
            f"\n  judge: rel={verdict.relevance} spe={verdict.specificity} "
            f"dep={verdict.depth}"
        )
        print(f"  理由：{verdict.reason}")
        print(f"  证据：{verdict.evidence}")

        labels[key] = {
            "round": turn.get("round", i + 1),
            "topic": topic,
            "question": question,
            "action": turn.get("action"),
            "training": turn.get("round", i + 1) <= training_rounds,
            "human": human,
            "judge": {
                "relevance": verdict.relevance,
                "specificity": verdict.specificity,
                "depth": verdict.depth,
            },
            "judge_detail": {
                "evidence": verdict.evidence,
                "reason": verdict.reason,
            },
        }
        save_labels(session_file, labels)
    return labels


# ---------- 报告 ----------


def write_report(session: dict, labels: dict, out_path: str = REPORT_PATH) -> str:
    """把一致性统计和分歧明细写成 Markdown 报告。"""
    stats = summarize_calibration(labels)
    rows = disagreements(labels)
    training_n = sum(1 for item in labels.values() if item.get("training"))
    scored_n = len(labels) - training_n

    lines = [
        "# judge 与人工标注一致性校准",
        "",
        f"> 会话：{session.get('file', '?')}；标注条数：{len(labels)}"
        f"（训练 {training_n} 条不计入，计入 kappa {scored_n} 条）；"
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 汇总",
        "",
        "| 维度 | 样本数 | 完全一致率 | ±1 一致率 | 二次加权 kappa | 结论 |",
        "|---|---|---|---|---|---|",
    ]
    for key in (*DIMENSIONS, "overall"):
        s = stats.get(key)
        if not s:
            continue
        label = "总体（三维展平）" if key == "overall" else DIM_LABELS[key]
        kappa_text = "N/A（无方差）" if s.get("degenerate") else f"{s['kappa']:.3f}"
        conclusion = (
            "样本无方差，kappa 不可解读"
            if s.get("degenerate")
            else verdict_for(s["kappa"])
        )
        lines.append(
            f"| {label} | {s['n']} | {s['exact']:.1%} | {s['within1']:.1%} "
            f"| {kappa_text} | {conclusion} |"
        )

    lines += [
        "",
        "判定标准：kappa ≥ 0.8 高度一致；0.6–0.8 中等；< 0.6 需重写 rubric 锚点。"
        "标注采用盲标——人工先打分、提交后才显示 judge 分数，避免锚定偏差。",
        "",
        "> ⚠️ **kappa 在样本缺少方差时会失效**（prevalence paradox）：当双方几乎"
        "全给同一个分数，随机期望一致度趋近 1，分母趋近 0，微小分歧会把 kappa "
        "压成负数。此时应以「完全一致率」为主、kappa 标 N/A，并补充低分样本。",
        "",
        "## 分歧明细（差值 ≥ 2 分）",
        "",
    ]
    if not rows:
        lines.append("无。")
    else:
        lines.append("| 轮次 | 维度 | 人工 | judge | 问题 | judge 理由 |")
        lines.append("|---|---|---|---|---|---|")
        for r in rows:
            lines.append(
                f"| {r['round']} | {DIM_LABELS[r['dimension']]} | {r['human']} "
                f"| {r['judge']} | {r['question'][:40]} | {r['reason'][:60]} |"
            )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


def parse_args(argv: list) -> tuple:
    """解析 `[session.json] [--training N]`，返回 (path, training_rounds)。"""
    path = None
    training = 0
    i = 0
    while i < len(argv):
        if argv[i] == "--training":
            if i + 1 >= len(argv):
                raise SystemExit("--training 后面要跟轮次数，例如 --training 5")
            training = int(argv[i + 1])
            i += 2
        else:
            path = argv[i]
            i += 1
    return path, training


def main():
    path, training_rounds = parse_args(sys.argv[1:])
    session = load_session(path)
    turns = session.get("turns") or []
    if not turns:
        raise SystemExit(f"{session.get('file', path)} 里没有轮次数据")

    labels = load_labels()
    mark_training(labels, training_rounds)
    remaining = len([t for i, t in enumerate(turns) if str(t.get("round", i + 1)) not in labels])
    print(f"[i] 会话 {session.get('file')}：共 {len(turns)} 轮，待标 {remaining} 条")
    if training_rounds:
        print(f"    轮次 1-{training_rounds} 记为训练样本，不计入一致性")
    if remaining:
        print("    输入 1-5 打分；q 保存并退出；s 跳过本条。\n")

    labels = annotate(session, labels, training_rounds=training_rounds)
    scored_n = sum(1 for item in labels.values() if not item.get("training"))
    if not labels:
        print("没有已标注的条目，不生成报告。")
        return
    if scored_n == 0:
        print("目前只有训练样本，还不能计算一致性。继续标后面的轮次。")
        return

    out = write_report(session, labels)
    stats = summarize_calibration(labels)
    print("\n=== 一致性结果 ===")
    for key, s in stats.items():
        label = "总体" if key == "overall" else DIM_LABELS[key]
        kappa_text = "N/A（无方差）" if s.get("degenerate") else f"{s['kappa']:.3f}"
        print(
            f"  {label}: 完全一致 {s['exact']:.1%} | ±1 {s['within1']:.1%} "
            f"| kappa {kappa_text}"
        )
    print(f"\n[i] 报告已写入 {out}")


if __name__ == "__main__":
    main()
