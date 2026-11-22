"""决策路由的自动指标：回答质量是否真的改变了追问策略。

脚本化场景 good / vague / evasive 的设计意图是——回答越含糊，
面试官越应该追问要细节。这里把设计意图变成可计算的指标：

    vague / evasive 的追问率，必须比 good 高出至少 margin。

纯函数，不调 LLM，可以直接进 CI；真实数据由 eval_judge.py 采集后传入。
"""
import time
from typing import Iterable

ACTIONS = ("followup", "switch_topic", "end")
HARD_SCENARIOS = ("vague", "evasive")
DEFAULT_MARGIN = 0.15
# 饱和率判定的默认间距：充分回答应当很少把话题追到上限，含糊回答则应当
# 大量顶满。间距取 0.6——留够单场噪声的余量，又能区分「几乎不饱和」和
# 「大部分饱和」这两种状态。
DEFAULT_SATURATION_MARGIN = 0.6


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


def aggregate_runs(values: list[float]) -> dict:
    """把多次运行的同一个指标聚合成分布描述。

    单次运行不可靠时（生成侧温度带来的措辞波动会级联影响决策），
    有意义的问题不再是「这次是多少」，而是「它的分布长什么样」。
    中位数比均值更抗单次极端值。
    """
    if not values:
        raise ValueError("没有可聚合的运行结果")
    ordered = sorted(values)
    n = len(ordered)
    median = (
        ordered[n // 2]
        if n % 2
        else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    )
    return {
        "n": n,
        "mean": round(sum(ordered) / n, 3),
        "median": round(median, 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
        "spread": round(ordered[-1] - ordered[0], 3),
        "values": [round(v, 3) for v in values],
    }


def followup_saturation(rounds: list, max_followups: int = 3) -> dict:
    """每个话题被追问了几轮，以及有多少话题被追到上限。

    全局追问率会被上限锁死：每话题最多追 3 轮，节奏最多是
    「换话题 + 追 3 轮」，追问率天花板 75%。回答质量的差别就压在最后
    那几个百分点里，測不出来。饱和率不受这个压缩影响——答得充分时
    面试官应当 1-2 轮就往下走，只有答不出东西才会一直磨到上限。
    """
    counts = {}
    order = []
    for r in rounds:
        topic = r.get("topic") or ""
        if topic not in counts:
            counts[topic] = 0
            order.append(topic)
        if (r.get("decision") or {}).get("action") == "followup":
            counts[topic] += 1

    n = len(order)
    if not n:
        return {
            "topics": 0,
            "saturated": 0,
            "saturation_rate": 0.0,
            "mean_followups": 0.0,
            "per_topic": {},
        }
    saturated = sum(1 for t in order if counts[t] >= max_followups)
    return {
        "topics": n,
        "saturated": saturated,
        "saturation_rate": round(saturated / n, 3),
        "mean_followups": round(sum(counts.values()) / n, 2),
        "per_topic": counts,
    }


def saturation_verdict(
    stats_by_scenario: dict, margin: float = DEFAULT_SATURATION_MARGIN
) -> dict:
    """含糊场景的话题饱和率必须显著高于 good。

    与 sensitivity_verdict 的方向一致（回答越差越该追问），但换了个
    刻度：看有多少话题被追到「问无可问」，而不是看全局追问占比。
    """
    good_stats = stats_by_scenario.get("good")
    if not good_stats:
        return {"ok": False, "failures": ["缺少 good 场景，无法比较"], "details": []}

    good = good_stats["saturation_rate"]
    details = []
    failures = []
    for name in HARD_SCENARIOS:
        stats = stats_by_scenario.get(name)
        if stats is None:
            failures.append(f"缺少 {name} 场景，无法比较")
            continue
        rate = stats["saturation_rate"]
        ok = rate >= good + margin - 1e-9
        details.append({"scenario": name, "saturation": rate, "ok": ok})
        if not ok:
            failures.append(
                f"{name} 饱和率 {rate:.2f} 未比 good {good:.2f} 高出 {margin:.2f}"
            )

    return {
        "ok": not failures and bool(details),
        "good": good,
        "margin": margin,
        "details": details,
        "failures": failures,
    }


def repeat_route_runs(runs: int, scenarios: list, runner, on_run=None) -> dict:
    """重复跑 N 次每个场景，返回每次快照与跨次分布。

    runner(answers) 必须返回 (rounds, actions)，与 run_scripted_interview
    同签名。抽成函数是为了让 eval_judge.py 复用同一套测量，而不是各自
    再实现一遍。
    """
    per_run = []
    started = time.perf_counter()

    for i in range(1, runs + 1):
        snapshot = {}
        for name, answers in scenarios:
            t = time.perf_counter()
            rounds, actions = runner(answers)
            rounds = [
                {"topic": r.get("topic"), "decision": r.get("decision")} for r in rounds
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
            if on_run:
                on_run(i, name, snapshot[name])
        per_run.append(snapshot)

    summary = {
        name: {
            "saturation": aggregate_runs(
                [r[name]["saturation_rate"] for r in per_run]
            ),
            "followup": aggregate_runs([r[name]["followup_rate"] for r in per_run]),
        }
        for name, _ in scenarios
    }

    followup_ok = sum(
        1
        for r in per_run
        if sensitivity_verdict(
            {name: {"followup": r[name]["followup_rate"]} for name, _ in scenarios}
        )["ok"]
    )
    saturation_ok = sum(
        1
        for r in per_run
        if saturation_verdict(
            {name: {"saturation_rate": r[name]["saturation_rate"]}
             for name, _ in scenarios}
        )["ok"]
    )

    return {
        "runs": runs,
        "total_seconds": round(time.perf_counter() - started, 1),
        "per_run": per_run,
        "summary": summary,
        "checks": {
            "runs": runs,
            "followup_margin_ok": followup_ok,
            "saturation_margin_ok": saturation_ok,
        },
        "note": "指标只做监控。生成侧 temperature=0.3 的措辞波动会级联影响决策，"
                "单次结果没有统计意义，看median和跨度。",
    }
