"""do 文件里"分样本"的 if 条件。

用户报过一个更隐蔽的问题：分支阈值填不了（前端 bug），修好之后又发现，即使填了，
导出的 ``analysis.do`` 也没照它分组——两列都写成 ``> cut``，低分组凭空变成高分组，
中位数分组还被写成均值。这个文件锁住三件事：

1. 阈值来自 ``_plan.json`` 里落盘的切点，不是在 Stata 里现算；
2. 高/低两组分别用 ``>`` 与 ``<=``（靠 ``col`` 尾字母 a/b 判断，不靠标签文字）；
3. 老计划文件没有切点时，退回"先 summarize 再分组"，并且仍分高低两侧。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.report.dofile import _het_condition  # noqa: E402


def test_cut_group_uses_recorded_threshold():
    prelude, cond = _het_condition(
        {"col": "g1a", "group_var": "lnage", "mode": "cut", "cut": 2.197225, "label": "年长"}
    )
    assert prelude is None
    assert cond == "lnage > 2.197225"


def test_low_group_is_the_complement():
    """低分组必须是 ``<=``：早先靠标签里有没有 \\leq 判断，自定义标签时判不出来。"""
    prelude, cond = _het_condition(
        {"col": "g1b", "group_var": "lnage", "mode": "cut", "cut": 2.197225, "label": "年轻"}
    )
    assert prelude is None
    assert cond == "lnage <= 2.197225"


def test_binary_group_uses_recorded_value():
    """自定义标签下 label 里没有 "= 0/1"，取值必须来自 value 字段。"""
    _, hi = _het_condition({"col": "g1a", "group_var": "soe", "mode": "binary", "value": 1.0})
    _, lo = _het_condition({"col": "g1b", "group_var": "soe", "mode": "binary", "value": 0.0})
    assert hi == "soe == 1"
    assert lo == "soe == 0"


def test_missing_cut_falls_back_to_summarize_and_keeps_both_sides():
    """老 _plan.json 没有 cut 字段：在 Stata 里现算，但仍要分得出高/低。"""
    prelude, hi = _het_condition({"col": "g2a", "group_var": "lnage", "mode": "median"})
    assert prelude and "summarize lnage" in prelude and "r(p50)" in prelude
    assert hi == "lnage > cut_lnage"

    _, lo = _het_condition({"col": "g2b", "group_var": "lnage", "mode": "median"})
    assert lo == "lnage <= cut_lnage"


def test_cut_mode_without_threshold_uses_median_not_mean():
    """「按阈值」这档没给数值时，估计脚本按中位数兜底，do 文件也必须跟着用中位数。"""
    prelude, _ = _het_condition({"col": "g3a", "group_var": "x", "mode": "cut"})
    assert prelude and "r(p50)" in prelude
