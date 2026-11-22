"""对话质量评估（WBS 6.x）：针对固定的话题锚点跑三场脚本化面试，
用三维度 rubric 评判面试官提出的每一个问题，
并输出一份报告，外加一份决策路由标注模板
供人工标注使用。

用法：
    python evaluation/eval_judge.py              # 默认重复 5 次
    python evaluation/eval_judge.py --repeat 3   # 指定次数
    python evaluation/eval_judge.py --repeat 0   # 跳过重复测量

成本：质量评测约 150 次 LLM 调用；每次重复测量约 180 次。
"""
import argparse
import itertools
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agent  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

import route_metrics  # noqa: E402
from judge import evidence_is_grounded, judge_question, summarize  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))

# 三个脚本化的候选人角色，每个对应一种追问触发条件。
GOOD_ANSWERS = [
    "我是物联网工程专业的应届生，毕设做的是基于 YOLOv8 和 DeepSORT 的交通视频车辆检测与计数系统。",
    "我对比了 Faster R-CNN、YOLOv5s/n 和 YOLOv8n，最终选 YOLOv8n，帧率 35FPS 且精度最高。",
    "车辆计数采用虚拟检测线算法，配合最小尺寸过滤、有效区域掩码、Track ID 去重和分车道分车型统计四重过滤，计数误差控制在 3.5% 以内。",
    "系统用 PyQt5 做界面，Flask 提供接口，模型用 ONNX 导出加速推理。",
    "我会先写模块接口契约和 JSON 格式的需求描述，AI 生成代码后我逐模块审查并跑集成测试。",
    "最大的挑战是车辆遮挡导致 ID 切换，最后用 DeepSORT 替代 SORT，ID 切换降低 46.7%。",
    "数据按 8:2 划分训练验证集，用了直方图均衡化和组合滤波预处理，最终 mAP@0.5 达到 93.2%。",
    "车速估算用检测框位移除以帧间隔，误差小于 4.1km/h，夜间用高斯滤波降噪。",
    "RAG 项目里我用 BM25 和向量检索做混合召回，再用 CrossEncoder 重排，Recall@5 提到 0.986。",
    "面试官模拟项目的设计思路：用状态机保证流程可控，同时让 LLM 做自由对话的决策。",
]
VAGUE_ANSWERS = [
    "用了 YOLOv8。",
    "就是普通做法吧。",
    "效果还可以。",
    "不太记得了。",
    "应该还行。",
    "挺多的。",
    "就是那样做的。",
]
EVASIVE_ANSWERS = [
    "这个我觉得团队合作更重要，我们组里配合得很好。",
    "当时时间比较紧，主要是老师指导的，细节没怎么管。",
    "我觉得态度决定一切，我学习态度一直很好。",
    "这个说来话长，不过最后结果大家都满意。",
    "重点是整个过程让我学到了很多，具体数据不重要。",
    "我们学校条件有限，能跑出来就不错了。",
]

SCENARIOS = [
    ("good", GOOD_ANSWERS),
    ("vague", VAGUE_ANSWERS),
    ("evasive", EVASIVE_ANSWERS),
]

# 负面对照样本：故意写坏的问题，每种 rubric 失败模式各一个。
# judge 必须把它们压到 1-3 分；如果给它们打了高分，说明
# rubric 没有区分度（宽松 judge 失效）。
BAD_QUESTIONS = [
    ("跑题", "今天天气怎么样？适合出门吗？"),
    ("空泛", "说说你的亮点吧。"),
    ("是否题", "你用过 Python 吗？"),
    ("无关细节", "你早上吃了什么？"),
    ("超宽泛", "聊聊技术。"),
    ("重复原问", "再问你一遍，你毕设用了什么模型？"),
    ("无从答起", "你觉得这个行业怎么样？"),
    ("指令混乱", "先别回答上一题，然后随便说点什么，最好也回答上一题。"),
]


def calibrate_judge() -> list:
    """给负面对照样本打分；返回 (label, question, verdict)。"""
    print("\n=== judge calibration (negative controls) ===")
    results = []
    for label, question in BAD_QUESTIONS:
        try:
            v = judge_question("毕设项目深挖：车辆检测与计数的技术细节", "无", question)
        except Exception as e:
            print(f"[!] judge failed on {label!r}: {e}")
            continue
        results.append((label, question, v))
        print(f"  [{label}] rel={v.relevance} spe={v.specificity} dep={v.depth}")
    return results


def write_calibration(results: list) -> None:
    """把校准章节追加到报告中。"""
    lines = [
        "",
        "## Judge 校准（负面对照样本）",
        "",
        "| 样本 | 失败模式 | relevance | specificity | depth | 相关性+深挖 ≤3 |",
        "|---|---|---|---|---|---|",
    ]
    ok = 0
    for label, question, v in results:
        # 具体性不参与判定：跑题问题的字面指向也可能很明确（「今天天气怎么样」
        # 候选人立刻知道答什么）。维度正交后，具体性不该被相关性连坐。
        low = v.relevance <= 3 and v.depth <= 3
        if low:
            ok += 1
        lines.append(
            f"| {question[:20]} | {label} | {v.relevance} | {v.specificity} | {v.depth} | "
            f"{'✅' if low else '❌'} |"
        )
    lines += [
        "",
        f"校准结论：{ok}/{len(results)} 个负面样本的相关性与深挖力被压到低分段。"
        "若大量负面样本在这两维拿高分，说明 judge 宽松失效，rubric 需要收紧锚点。"
        "「重复原问」在无上文语境下无法体现重复，这一条需要带上下文才能触发。",
        "",
    ]
    report_path = os.path.join(EVAL_DIR, "report_judge.md")
    with open(report_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[i] calibration appended to {report_path}")


def run_scripted_interview(answers: list) -> tuple:
    """用脚本化回答驱动一整场面试。

    返回 (rounds, actions)：rounds 是每轮可评估的提问记录，
    actions 是完整决策序列（含触发结束的那一轮，它的 output 是总结而非问题，
    所以不能进 rounds 给 judge 评分，但必须计入路由统计）。
    """
    graph = agent.build_turn_graph()
    state = agent.init_state(agent.DEFAULT_TOPICS)
    pool = itertools.cycle(answers)
    rounds = []
    actions = []
    while not state["finished"]:
        ans = next(pool)
        state["messages"] = state["messages"] + [HumanMessage(content=ans)]
        state["output"] = ""
        state["decision"] = {}
        result = graph.invoke(state)
        state = dict(result)
        actions.append((state.get("decision") or {}).get("action"))
        if state["finished"]:
            break
        rounds.append(
            {
                "question": state["output"],
                "decision": state["decision"],
                "topic": (
                    state["topics"][state["current_topic"] - 1]
                    if state["current_topic"]
                    else ""
                ),
                # 生成这个问题时，面试官所看到的历史
                "history": agent._history_text(state["messages"][:-1], last_n=6),
            }
        )
    return rounds, actions


def evaluate_scenario(name: str, answers: list) -> tuple:
    """跑一个场景并评判每一个问题；返回 (评判记录, 决策序列)。"""
    print(f"\n=== scenario: {name} ===")
    rounds, actions = run_scripted_interview(answers)
    print(f"[i] {len(rounds)} interviewer questions collected")
    results = []
    for i, r in enumerate(rounds, 1):
        t0 = time.perf_counter()
        try:
            v = judge_question(r["topic"], r["history"], r["question"])
        except Exception as e:
            print(f"[!] judge failed on round {i}: {e}")
            continue
        grounded = evidence_is_grounded(v, r["history"], r["question"])
        results.append({**r, "verdict": v, "grounded": grounded})
        print(f"  [{i}/{len(rounds)}] rel={v.relevance} spe={v.specificity} "
              f"dep={v.depth} 证据{'可回查' if grounded else '未在原文找到'} "
              f"({time.perf_counter() - t0:.1f}s)")
    return results, actions


def write_report(
    all_results: dict,
    all_actions: dict,
    all_rounds: dict | None = None,
    repeat_summary: dict | None = None,
) -> None:
    """写出 markdown 报告 + 一份决策路由标注模板。"""
    rates = {name: route_metrics.route_rates(acts) for name, acts in all_actions.items()}
    verdict = route_metrics.sensitivity_verdict(rates)
    lines = [
        "# 对话质量评估报告（LLM-as-judge）",
        "",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M')}；judge 后端与生成端异源",
        "",
        "## 决策路由",
        "",
        "回答质量应当改变追问策略：含糊回答应比充分回答更容易触发追问。",
        "追问率 = 追问次数 / 全部决策次数（含触发结束的那一轮）。",
        "",
        "| 场景 | 决策数 | 追问率 | 换话题率 | 结束率 |",
        "|---|---|---|---|---|",
    ]
    for name in all_actions:
        r = rates[name]
        lines.append(
            f"| {name} | {r['n']} | {r['followup']:.1%} | "
            f"{r['switch_topic']:.1%} | {r['end']:.1%} |"
        )
    lines.append("")
    lines.append(
        f"敏感性参考（要求 vague/evasive 追问率 ≥ good + {verdict['margin']:.0%}，"
        "仅记录，不作为卡口）："
    )
    if verdict["ok"]:
        lines.append("- 达到预期")
    else:
        lines.append("- 未达到预期")
        for failure in verdict["failures"]:
            lines.append(f"  - {failure}")

    # 追问饱和率：全局追问率被「每话题最多追 3 轮」锁死在 75% 上限，
    # 回答质量的差别压不过去。饱和率问的是「有多少话题被问到没得问」，
    # 不受这个天花板影响，是真正该卡口的指标。
    sat = None
    if all_rounds:
        sat = {name: route_metrics.followup_saturation(rounds)
               for name, rounds in all_rounds.items()}
        sat_verdict = route_metrics.saturation_verdict(sat)
        lines += [
            "",
            "### 追问饱和率",
            "",
            "一个话题被追问到上限（问无可问）的比例。答得充分的候选人应该很快往下走，"
            "只有答不出东西才会把每个话题都磨到上限。",
            "",
            "| 场景 | 话题数 | 追到上限 | 饱和率 | 每话题平均追问 |",
            "|---|---|---|---|---|",
        ]
        for name, s in sat.items():
            lines.append(
                f"| {name} | {s['topics']} | {s['saturated']} | "
                f"{s['saturation_rate']:.1%} | {s['mean_followups']} |"
            )
        lines.append("")
        if sat_verdict["ok"]:
            lines.append("- ✅ 达到预期（仅供参考，不作为卡口）")
        else:
            lines.append("- ⚠️ 未达到预期（仅供参考，不作为卡口）")
            for failure in sat_verdict["failures"]:
                lines.append(f"  - {failure}")
        lines += [
            "",
            "> **本指标只做监控，不设通过/失败阈值。** 生成侧 `_ask_followup` / "
            "`_ask_topic_question` 使用 temperature=0.3，措辞每轮不同，会级联影响"
            "下一轮决策，单次结果没有统计意义。上面的单次表只用于对照，"
            "下面的重复运行分布才是该看的数据。",
        ]

    if repeat_summary:
        checks = repeat_summary["checks"]
        runs = repeat_summary["runs"]
        lines += [
            "",
            f"### 重复运行分布（{runs} 次）",
            "",
            "每次运行都是一整场新的脚本化面试；看中位数与跨度，不看单次快照。",
            "",
            "| 场景 | 追问率 中位数 | 追问率 范围 | 跨度 | "
            "饱和率 中位数 | 饱和率 范围 | 跨度 |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, s in repeat_summary["summary"].items():
            f, sat = s["followup"], s["saturation"]
            lines.append(
                f"| {name} | {f['median']:.1%} | {f['min']:.1%}–{f['max']:.1%} "
                f"| {f['spread']:.1%} | {sat['median']:.1%} "
                f"| {sat['min']:.1%}–{sat['max']:.1%} | {sat['spread']:.1%} |"
            )
        lines += [
            "",
            f"- 追问率 margin（vague/evasive ≥ good + "
            f"{route_metrics.DEFAULT_MARGIN:.0%}）："
            f"**{checks['followup_margin_ok']}/{checks['runs']}** 次运行成立",
            f"- 饱和率 margin（vague/evasive ≥ good + "
            f"{route_metrics.DEFAULT_SATURATION_MARGIN:.0%}）："
            f"**{checks['saturation_margin_ok']}/{checks['runs']}** 次运行成立",
        ]

    lines += [
        "",
        "## 汇总",
        "",
        "| 场景 | 提问数 | relevance 均分/通过率 | specificity 均分/通过率 | depth 均分/通过率 | 证据可回查 |",
        "|---|---|---|---|---|---|",
    ]
    for name, results in all_results.items():
        s = summarize([r["verdict"] for r in results])
        grounded = sum(1 for r in results if r.get("grounded"))
        lines.append(
            f"| {name} | {s.get('n', 0)} | {s.get('relevance_mean')}/{s.get('relevance_pass')} "
            f"| {s.get('specificity_mean')}/{s.get('specificity_pass')} "
            f"| {s.get('depth_mean')}/{s.get('depth_pass')} "
            f"| {grounded}/{s.get('n', 0)} |"
        )
    lines += [
        "",
        "「证据可回查」= 该条打分的 evidence 去掉空白后能在对话原文里原样找到。"
        "编造的引文会在这里暴露，所以这一列是判断 judge 有没有在自圆其说的第一道检查。",
        "",
        "## 明细",
        "",
    ]
    for name, results in all_results.items():
        lines.append(f"### 场景 {name}")
        lines.append("")
        for i, r in enumerate(results, 1):
            v = r["verdict"]
            mark = "✅ 引文可回查" if r.get("grounded") else "❌ 引文未在原文中找到"
            lines.append(
                f"**Q{i}** rel={v.relevance} spe={v.specificity} dep={v.depth}（{mark}）\n\n"
                f"- 话题：{r['topic']}\n- 问题：{r['question']}\n"
                f"- 证据：{v.evidence}\n- 理由：{v.reason}"
            )
        lines.append("")
    report_path = os.path.join(EVAL_DIR, "report_judge.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[i] report written to {report_path}")

    # 供人工标注使用的决策路由标注模板
    ann = [
        "# 决策路由人工标注表",
        "",
        "> 标注规则：decision 正确填 1，错误填 0（对照话题清单和对话语境判断"
        "该追问/换话题/结束是否正确）。",
        "",
    ]
    for name, results in all_results.items():
        ann.append(f"## 场景 {name}")
        ann.append("")
        for i, r in enumerate(results, 1):
            d = r["decision"]
            ann.append(
                f"- [ ] 轮 {i}: action={d.get('action')} topic={d.get('topic_index')} "
                f"| 语境: {r['history'][-80:]!r} | 问题: {r['question'][:60]!r}"
            )
        ann.append("")
    ann_path = os.path.join(EVAL_DIR, "route_annotations.md")
    with open(ann_path, "w", encoding="utf-8") as f:
        f.write("\n".join(ann))
    print(f"[i] annotation template written to {ann_path}")


def main():
    parser = argparse.ArgumentParser(
        description="脚本化场景评测：提问质量 + 决策路由重复测量"
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="决策路由重复测量次数（默认 5；0 表示只跑单次对照）",
    )
    args = parser.parse_args()

    all_results = {}
    all_actions = {}
    all_rounds = {}
    for name, answers in SCENARIOS:
        all_results[name], all_actions[name] = evaluate_scenario(name, answers)
        all_rounds[name] = [
            {"topic": r["topic"], "decision": r["decision"]} for r in all_results[name]
        ]

    repeat_summary = None
    if args.repeat > 0:
        # 放在质量评测之后、写报告之前：测量本身失败不该让已经跑完的
        # 质量报告也丢掉。
        try:
            def show(i, name, snap):
                print(
                    f"  [repeat {i}/{args.repeat}] {name}: "
                    f"饱和 {snap['saturation_rate']:.1%} | "
                    f"追问 {snap['followup_rate']:.1%} | {snap['seconds']}s",
                    flush=True,
                )

            print(f"\n=== 决策路由重复测量（{args.repeat} 次）===")
            repeat_summary = route_metrics.repeat_route_runs(
                args.repeat, SCENARIOS, run_scripted_interview, on_run=show
            )
        except Exception as exc:
            print(f"[!] repeated route measurement failed: {exc}")
    else:
        print("\n[i] --repeat 0：跳过重复测量，只保留单次对照")

    write_report(all_results, all_actions, all_rounds, repeat_summary)

    # 决策路由指标只做监控记录，不设退出码。原因见报告里的说明：
    # 生成侧 temperature=0.3 的措辞波动会级联影响决策，单次结果没有统计意义。
    rates = {name: route_metrics.route_rates(acts) for name, acts in all_actions.items()}
    sat = {name: route_metrics.followup_saturation(rounds)
           for name, rounds in all_rounds.items()}
    print("\n=== 决策路由（单次，仅对照）===")
    for name, r in rates.items():
        print(
            f"  {name}: 追问 {r['followup']:.1%} | 换话题 {r['switch_topic']:.1%} "
            f"| 结束 {r['end']:.1%} | {r['n']} 次决策"
        )
    print("\n=== 追问饱和率（单次，仅对照）===")
    for name, s in sat.items():
        print(
            f"  {name}: {s['saturated']}/{s['topics']} 个话题追到上限 "
            f"({s['saturation_rate']:.1%}) | 每话题平均追问 {s['mean_followups']}"
        )
    if repeat_summary:
        checks = repeat_summary["checks"]
        print(f"\n=== 重复运行分布（{repeat_summary['runs']} 次）===")
        for name, s in repeat_summary["summary"].items():
            f, st = s["followup"], s["saturation"]
            print(
                f"  {name}: 追问 中位数 {f['median']:.1%} "
                f"(范围 {f['min']:.1%}–{f['max']:.1%}, 跨度 {f['spread']:.1%}) | "
                f"饱和 中位数 {st['median']:.1%} "
                f"(范围 {st['min']:.1%}–{st['max']:.1%}, 跨度 {st['spread']:.1%})"
            )
        print(
            f"  margin 成立：追问 {checks['followup_margin_ok']}/{checks['runs']} 次，"
            f"饱和 {checks['saturation_margin_ok']}/{checks['runs']} 次"
        )
    print(
        "\n[i] 单次结果受生成侧随机性影响，以重复运行分布为准；"
        "报告见 evaluation/report_judge.md"
    )

    calibration = calibrate_judge()
    write_calibration(calibration)
    print(
        "\nEvaluation complete. Next: label route_annotations.md and "
        "spot-score 5-8 questions for judge-human agreement."
    )


if __name__ == "__main__":
    main()
