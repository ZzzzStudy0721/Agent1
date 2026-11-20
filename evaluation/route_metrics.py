"""决策路由的自动指标：回答质量是否真的改变了追问策略。

脚本化场景 good / vague / evasive 的设计意图是——回答越含糊，
面试官越应该追问要细节。这里把设计意图变成可计算的指标：

    vague / evasive 的追问率，必须比 good 高出至少 margin。

纯函数，不调 LLM，可以直接进 CI；真实数据由 eval_judge.py 采集后传入。
"""
from typing import Iterable

ACTIONS = ("followup", "switch_topic", "end")
HARD_SCENARIOS = ("vague", "evasive")
DEFAULT_MARGIN = 0.15


def route_rates(actions: Iterable[str]) -> dict:
    """动作序列 → 各动作占比；未知动作忽略。"""
    counts = dict.fromkeys(ACTIONS, 0)
    for action in actions:
        if action in counts:
            counts[action] += 1
    n = sum(counts.values())
    rates = {a: (round(counts[a] / n, 3) if n else 0.0) for a in ACTIONS}
    rates["n"] = n
    return rates


def sensitivity_verdict(
    rates_by_scenario: dict, margin: float = DEFAULT_MARGIN
) -> dict:
    """检查含糊场景的追问率是否显著高于 good。

    margin 用绝对百分点而不是倍数：问答质量差时追问率可能从 0.2 涨到
    0.6，倍数很夸张，但从 0.7 涨到 0.8 只差 0.1，倍数只有 1.14——
    倍数会把后一种情况误判成失效。
    """
    good = (rates_by_scenario.get("good") or {}).get("followup")
    if good is None:
        return {"ok": False, "failures": ["缺少 good 场景，无法比较"], "details": []}

    details = []
    failures = []
    for name in HARD_SCENARIOS:
        rates = rates_by_scenario.get(name)
        if rates is None:
            failures.append(f"缺少 {name} 场景，无法比较")
            continue
        rate = rates["followup"]
        ok = rate + 1e-9 >= good + margin
        details.append({"scenario": name, "followup": rate, "ok": ok})
        if not ok:
            failures.append(
                f"{name} 追问率 {rate:.2f} 未比 good {good:.2f} 高出 {margin:.2f}"
            )

    return {
        "ok": not failures and bool(details),
        "good": good,
        "margin": margin,
        "details": details,
        "failures": failures,
    }
