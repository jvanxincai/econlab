"""评测集自身的回归测试：110 条标注齐全，且 grader 方向判定全部正确。"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE / "benchmark"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(HERE.parent / "src"))


def test_benchmark_cases_are_labeled_and_balanced():
    import run_eval as RE

    cases = RE.load_cases("all")
    assert len(cases) == 110
    assert sum(bool(c["should_pass"]) for c in cases) == 50
    assert sum(not c["should_pass"] for c in cases) == 60
    # 专业性负例（B 定位）必须齐备：占位符/辩护口吻/工程贡献/孤儿引用/数字冲突/
    # 因果越界/真值叙事/报菜名/套话/机制越界
    prof = {c.get("defect") for c in cases if c.get("case_id", "").startswith("T0") and
            int(c["case_id"][1:]) >= 41}
    assert prof == {"placeholder", "defense", "engineering", "orphan_citation",
                    "number_conflict", "causal_overreach", "truth_talk", "listing",
                    "cliche", "mech_causal"}
    for case in cases:
        expected = case["expected"]
        assert expected.get("answer"), case["case_id"]
        assert expected.get("result_ids"), case["case_id"]
        assert expected.get("term_ids"), case["case_id"]
        assert expected.get("values"), case["case_id"]
        assert case.get("reference_solution"), case["case_id"]


def test_graders_accept_reference_and_reject_defects():
    import rules as R
    import run_eval as RE

    cases = RE.load_cases("all")
    art = RE.reference_artifacts()
    records = RE.evaluate_trial(cases, art, 0, None)
    wrong = [r["case_id"] for r in records if r["case_score"] < R.CASE_PASS]
    assert wrong == [], f"评分器方向错判: {wrong}"
