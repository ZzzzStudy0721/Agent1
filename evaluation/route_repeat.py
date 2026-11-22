"""重复运行决策路由评估，输出指标分布而不是单次快照。

为什么需要它：生成侧 `_ask_followup` / `_ask_topic_question` 用
temperature=0.3，措辞每轮不同，会经决策输入级联放大。同一份代码三次
运行的 good 饱和率实测为 33% / 50% / 80%，单次结果说明不了任何问题。

测量逻辑在 route_metrics.repeat_route_runs，eval_judge.py 复用同一份；
这个脚本只是独立 CLI。

用法：
    python evaluation/route_repeat.py        # 默认 3 次
    python evaluation/route_repeat.py 5      # 跑 5 次

成本：每次约 60 次 LLM 调用。
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from eval_judge import SCENARIOS, run_scripted_interview  # noqa: E402
from route_metrics import repeat_route_runs  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(EVAL_DIR, "route_repeat.json")


def main(argv: list) -> None:
    runs = int(argv[1]) if len(argv) > 1 else 3

    def show(i, name, snap):
        print(
            f"  [run {i}/{runs}] {name}: 饱和 {snap['saturation_rate']:.1%} "
            f"| 追问 {snap['followup_rate']:.1%} | {snap['topics']} 个话题 "
            f"| {snap['seconds']}s",
            flush=True,
        )

    result = repeat_route_runs(runs, SCENARIOS, run_scripted_interview, on_run=show)

    print("\n=== 分布（多次运行）===")
    for name, s in result["summary"].items():
        sat = s["saturation"]
        print(
            f"  {name}: 饱和率 中位数 {sat['median']:.1%} "
            f"(范围 {sat['min']:.1%}–{sat['max']:.1%}, 跨度 {sat['spread']:.1%}) "
            f"| 追问率 中位数 {s['followup']['median']:.1%}"
        )
    checks = result["checks"]
    print(
        f"  灵敏度 margin 成立 {checks['followup_margin_ok']}/{checks['runs']} 次；"
        f"饱和率 margin 成立 {checks['saturation_margin_ok']}/{checks['runs']} 次"
    )

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[i] {result['total_seconds']}s | 结果已写入 {OUT_PATH}")


if __name__ == "__main__":
    main(sys.argv)
