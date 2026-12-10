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


def test_claim_traceability_reads_values_when_answer_is_placeholder():
    """text 族的 answer 是占位说明，期望数字在 expected.values 里。

    若只从 answer 取数字，该指标恒为 0，会把所有 text 族正例的 case_score
    一起压到门槛以下——与生成层质量无关的假失败。
    """
    import graders as G

    cases = {c["case_id"]: c for c in
             (__import__("json").loads(l) for l in
              (BENCH / "cases" / "text.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    case = cases["T012"]
    assert not any(ch.isdigit() for ch in str(case["expected"]["answer"])), "该用例的 answer 应为占位串"

    art = __import__("run_eval").reference_artifacts()
    grade = G.claim_traceability(case, art)
    assert grade.score > 0.0, f"占位 answer 的用例不该拿 0 分，实际 {grade.score}"
    assert "reason" not in grade.evidence or grade.evidence.get("reason") != "预期答案没有可追溯数字"


def test_claim_traceability_accepts_integer_and_thousands_forms():
    """样本量 N 在正文里写 25000 或 25,000，不能要求 25000.000。"""
    import graders as G

    assert G._fmt_num(25000) == "25000"
    assert G._fmt_num(0.2524708517) == "0.252"
    assert G._with_thousands("25000") == "25,000"
    assert G._with_thousands("250") == "250"

    art = __import__("run_eval").reference_artifacts()
    art.all_text = art.all_text + "\n样本量为 25,000 个观测。\n"
    cases = {c["case_id"]: c for c in
             (__import__("json").loads(l) for l in
              (BENCH / "cases" / "text.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    grade = G.claim_traceability(cases["T012"], art)
    assert grade.score >= 0.99, f"整数形态的 N 未被识别，实际 {grade.score} {grade.evidence}"
