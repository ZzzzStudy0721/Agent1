"""重复运行决策路由评估，输出指标分布而不是单次快照。

为什么需要它：生成侧 `_ask_followup` / `_ask_topic_question` 用
temperature=0.3，措辞每轮不同，会经决策输入级联放大。同一份代码三次
运行的 good 饱和率实测为 33% / 50% / 80%，单次结果说明不了任何问题。

用法：
    python evaluation/route_repeat.py        # 默认 3 次
    python evaluation/route_repeat.py 5      # 跑 5 次

成本：每次约 60 次 LLM 调用。
"""
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from eval_judge import SCENARIOS, run_scripted_interview  # noqa: E402
from route_metrics import aggregate_runs, followup_saturation, route_rates  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(EVAL_DIR, "route_repeat.json")


def main(argv: list) -> None:
    runs = int(argv[1]) if len(argv) > 1 else 3
    per_run = []          # 每次运行：{scenario: {"saturation":..., "followup":...}}
    started = time.perf_counter()

    for i in range(1, runs + 1):
        snapshot = {}
        for name, answers in SCENARIOS:
            t = time.perf_counter()
            rounds, actions = run_scripted_interview(answers)
            rounds = [
                {"topic": r["topic"], "decision": r["decision"]} for r in rounds
            ]
            sat = followup_saturation(rounds)
            rate = route_rates(actions)["followup"]
            snapshot[name] = {
                "saturation_rate": sat["saturation_rate"],
                "mean_followups": sat["mean_followups"],
                "topics": sat["topics"],
                "followup_rate": rate,
                "seconds": round(time.perf_counter() - t, 1),
            }
            print(
                f"  [run {i}/{runs}] {name}: 饱和 {sat['saturation_rate']:.1%} "
                f"| 追问 {rate:.1%} | {sat['topics']} 个话题 "
                f"| {snapshot[name]['seconds']}s",
                flush=True,
            )
        per_run.append(snapshot)

    summary = {}
    for name, _ in SCENARIOS:
        summary[name] = {
            "saturation": aggregate_runs([r[name]["saturation_rate"] for r in per_run]),
            "followup": aggregate_runs([r[name]["followup_rate"] for r in per_run]),
        }

    print("\n=== 分布（多次运行）===")
    for name, s in summary.items():
        sat = s["saturation"]
        print(
            f"  {name}: 饱和率 中位数 {sat['median']:.1%} "
            f"(范围 {sat['min']:.1%}–{sat['max']:.1%}, 跨度 {sat['spread']:.1%}) "
            f"| 追问率 中位数 {s['followup']['median']:.1%}"
        )

    result = {
        "runs": runs,
        "total_seconds": round(time.perf_counter() - started, 1),
        "per_run": per_run,
        "summary": summary,
        "note": "指标只做监控。生成侧 temperature=0.3 的措辞波动会级联影响决策，"
                "单次结果没有统计意义，看median和跨度。",
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[i] {result['total_seconds']}s | 结果已写入 {OUT_PATH}")


if __name__ == "__main__":
    main(sys.argv)
