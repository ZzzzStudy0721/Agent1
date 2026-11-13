"""judge 校准模块的纯逻辑测试（不调 LLM）。

覆盖：二次加权 kappa 的边界与手算值、一致率统计、分歧筛选、
结论档位，以及交互标注的盲标顺序（judge 必须晚于人工输入才被调用）。
"""
import os
import sys
from types import SimpleNamespace

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

import judge_calibration as jc  # noqa: E402


# ---------- kappa ----------


def test_kappa_perfect_agreement_is_one():
    assert jc.quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0


def test_kappa_complete_reversal_is_minus_one():
    assert jc.quadratic_weighted_kappa([1, 5], [5, 1]) == -1.0


def test_kappa_known_value():
    """手算案例：相邻错位一条链，kappa 应为 0.8。"""
    assert abs(jc.quadratic_weighted_kappa([1, 2, 3, 4, 5], [2, 3, 4, 5, 5]) - 0.8) < 1e-9


def test_kappa_distinguishes_one_off_from_four_off():
    """二次加权的意义：同样错了一条，差 4 分比差 1 分扣得更狠。"""
    one_off = jc.quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 4])
    four_off = jc.quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 1])
    assert one_off > four_off


def test_kappa_requires_matching_lengths():
    try:
        jc.quadratic_weighted_kappa([1, 2], [1])
        raise AssertionError("长度不一致时应报错")
    except ValueError:
        pass


def test_kappa_rejects_empty():
    try:
        jc.quadratic_weighted_kappa([], [])
        raise AssertionError("空样本应报错")
    except ValueError:
        pass


# ---------- 一致率 ----------


def test_agreement_stats_flags_zero_variance():
    """双方全打同一个分时，kappa 没有定义，必须标成退化而不是报 1.0。"""
    s = jc.agreement_stats([5, 5, 5], [5, 5, 5])
    assert s["exact"] == 1.0
    assert s["degenerate"] is True


def test_agreement_stats_not_degenerate_when_scores_vary():
    s = jc.agreement_stats([5, 5, 4], [5, 5, 5])
    assert s["degenerate"] is False


def test_agreement_stats_counts_exact_and_within_one():
    s = jc.agreement_stats([5, 3, 1, 4], [5, 4, 3, 4])
    assert s["n"] == 4
    assert s["exact"] == 0.5        # 5/5、4/4 对上
    assert s["within1"] == 0.75     # 再加 3/4 差 1
    assert -1.0 <= s["kappa"] <= 1.0


def test_summarize_flattens_every_dimension():
    labels = {
        "1": {
            "human": {"relevance": 5, "specificity": 4, "depth": 3},
            "judge": {"relevance": 5, "specificity": 4, "depth": 3},
        },
        "2": {
            "human": {"relevance": 2, "specificity": 2, "depth": 2},
            "judge": {"relevance": 2, "specificity": 2, "depth": 2},
        },
    }
    s = jc.summarize_calibration(labels)
    for dim in jc.DIMENSIONS:
        assert s[dim]["n"] == 2
        assert s[dim]["kappa"] == 1.0
    assert s["overall"]["n"] == 6      # 三维展平
    assert s["overall"]["kappa"] == 1.0


def test_summarize_skips_incomplete_items():
    labels = {
        "1": {"human": {"relevance": 5}, "judge": {"relevance": 4}},
        "2": {"human": {"relevance": 3, "depth": 3}, "judge": {"relevance": 3}},
    }
    s = jc.summarize_calibration(labels)
    assert s["relevance"]["n"] == 2
    assert "depth" not in s


# ---------- 分歧与结论 ----------


def test_disagreements_only_reports_gaps_at_or_above_threshold():
    labels = {
        "1": {
            "round": 1,
            "question": "q1",
            "human": {"relevance": 5, "specificity": 5, "depth": 5},
            "judge": {"relevance": 2, "specificity": 5, "depth": 4},
        },
        "2": {
            "round": 2,
            "question": "q2",
            "human": {"relevance": 3, "specificity": 3, "depth": 3},
            "judge": {"relevance": 2, "specificity": 4, "depth": 3},
        },
    }
    rows = jc.disagreements(labels)
    assert len(rows) == 1          # 只有 relevance 差 3 分
    assert rows[0]["dimension"] == "relevance"
    assert rows[0]["human"] == 5 and rows[0]["judge"] == 2


def test_summarize_excludes_training_samples():
    """训练样本是边看解释边标的，混进 kappa 会把一致性人为抬高。"""
    labels = {
        "1": {
            "training": True,
            "human": {"relevance": 5, "specificity": 5, "depth": 5},
            "judge": {"relevance": 5, "specificity": 5, "depth": 5},
        },
        "2": {
            "human": {"relevance": 3, "specificity": 3, "depth": 3},
            "judge": {"relevance": 3, "specificity": 3, "depth": 3},
        },
    }
    s = jc.summarize_calibration(labels)
    assert s["relevance"]["n"] == 1          # 只有轮 2 计入
    assert s["overall"]["n"] == 3


def test_disagreements_excludes_training_samples():
    labels = {
        "1": {
            "training": True,
            "human": {"relevance": 5, "specificity": 5, "depth": 5},
            "judge": {"relevance": 1, "specificity": 5, "depth": 5},
        }
    }
    assert jc.disagreements(labels) == []


def test_mark_training_backfills_existing_labels():
    labels = {
        "1": {"round": 1, "human": {}, "judge": {}},
        "6": {"round": 6, "human": {}, "judge": {}},
    }
    jc.mark_training(labels, 5)
    assert labels["1"].get("training") is True
    assert "training" not in labels["6"]


def test_verdict_thresholds():
    assert "高度一致" in jc.verdict_for(0.85)
    assert "中等一致" in jc.verdict_for(0.7)
    assert "一致性不足" in jc.verdict_for(0.5)


# ---------- 交互标注 ----------


class _ScriptedInput:
    """按剧本逐次返回输入，并记录调用顺序。"""

    def __init__(self, answers):
        self._answers = list(answers)
        self.calls = []

    def __call__(self, prompt):
        self.calls.append(prompt)
        return self._answers.pop(0)


def _fake_judge(v):
    def fn(topic, history, question):
        v["called_with"] = (topic, history, question)
        return SimpleNamespace(
            relevance=v["scores"][0],
            specificity=v["scores"][1],
            depth=v["scores"][2],
            evidence="原文",
            reason="理由",
        )

    return fn


def test_annotate_runs_judge_only_after_human_scores(monkeypatch):
    """盲标的核心：judge 必须在三次人工输入之后才被调用。"""
    monkeypatch.setattr(jc, "save_labels", lambda *a, **k: None)
    order = []

    class RecordingInput(_ScriptedInput):
        def __call__(self, prompt):
            order.append("human")
            return super().__call__(prompt)

    def fake_judge(topic, history, question):
        order.append("judge")
        return SimpleNamespace(
            relevance=4, specificity=4, depth=4, evidence="原文", reason="理由"
        )

    session = {
        "file": "fake.json",
        "turns": [{"round": 1, "topic": "t", "question": "q", "answer": "a"}],
    }
    labels = jc.annotate(
        session, {}, input_fn=RecordingInput(["5", "4", "3"]), judge_fn=fake_judge
    )
    assert order == ["human", "human", "human", "judge"]
    assert labels["1"]["human"] == {"relevance": 5, "specificity": 4, "depth": 3}
    assert labels["1"]["judge"] == {"relevance": 4, "specificity": 4, "depth": 4}


def test_annotate_skips_already_labelled_turns(monkeypatch):
    monkeypatch.setattr(jc, "save_labels", lambda *a, **k: None)
    called = []

    def fake_judge(topic, history, question):
        called.append(question)
        return SimpleNamespace(
            relevance=1, specificity=1, depth=1, evidence="", reason=""
        )

    session = {
        "file": "fake.json",
        "turns": [
            {"round": 1, "topic": "t", "question": "q1", "answer": "a"},
            {"round": 2, "topic": "t", "question": "q2", "answer": "a"},
        ],
    }
    existing = {
        "1": {
            "round": 1,
            "human": {"relevance": 5, "specificity": 5, "depth": 5},
            "judge": {"relevance": 5, "specificity": 5, "depth": 5},
        }
    }
    labels = jc.annotate(
        session,
        existing,
        input_fn=_ScriptedInput(["3", "3", "3"]),
        judge_fn=fake_judge,
    )
    assert called == ["q2"]           # 只对新的一轮调 judge
    assert set(labels) == {"1", "2"}


def test_annotate_marks_training_rounds(monkeypatch):
    monkeypatch.setattr(jc, "save_labels", lambda *a, **k: None)
    session = {
        "file": "fake.json",
        "turns": [
            {"round": 1, "topic": "t", "question": "q1", "answer": "a"},
            {"round": 2, "topic": "t", "question": "q2", "answer": "a"},
        ],
    }
    labels = jc.annotate(
        session,
        {},
        input_fn=_ScriptedInput(["5", "5", "5", "4", "4", "4"]),
        judge_fn=_fake_judge({"scores": [5, 5, 5]}),
        training_rounds=1,
    )
    assert labels["1"]["training"] is True
    assert labels["2"]["training"] is False


def test_parse_args_accepts_path_and_training():
    assert jc.parse_args([]) == (None, 0)
    assert jc.parse_args(["s.json", "--training", "5"]) == ("s.json", 5)
    assert jc.parse_args(["--training", "5"]) == (None, 5)


def test_annotate_quit_saves_and_stops(monkeypatch):
    saved = []
    monkeypatch.setattr(jc, "save_labels", lambda f, l: saved.append(len(l)))

    session = {
        "file": "fake.json",
        "turns": [
            {"round": 1, "topic": "t", "question": "q1", "answer": "a"},
            {"round": 2, "topic": "t", "question": "q2", "answer": "a"},
        ],
    }
    labels = jc.annotate(
        session,
        {},
        input_fn=_ScriptedInput(["5", "q"]),
        judge_fn=_fake_judge({"scores": [5, 5, 5]}),
    )
    assert labels == {}
    assert saved and saved[-1] == 0


def test_annotate_rejects_out_of_range_then_accepts(monkeypatch):
    monkeypatch.setattr(jc, "save_labels", lambda *a, **k: None)
    session = {
        "file": "fake.json",
        "turns": [{"round": 1, "topic": "t", "question": "q", "answer": "a"}],
    }
    labels = jc.annotate(
        session,
        {},
        input_fn=_ScriptedInput(["9", "abc", "4", "4", "4"]),
        judge_fn=_fake_judge({"scores": [4, 4, 4]}),
    )
    assert labels["1"]["human"]["relevance"] == 4


if __name__ == "__main__":
    import inspect

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        if inspect.signature(fn).parameters:
            continue  # 需要 monkeypatch 的用例交给 pytest
        fn()
    print(f"\n{len(tests)} tests collected; ran the ones needing no fixtures")
