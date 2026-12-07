"""三层分析方案的契约：设计解析、稳健性/异质性/中介的整理规则、正文措辞。

这里不碰 pandas 与 pyfixest——只测"用户勾了什么"到"估计脚本收到什么"这一段，
以及报告层几处容易被 0.0 与空值坑到的判断。
"""

from __future__ import annotations

import pytest

from econlab.design import HET_MODES, ROBUST_KINDS, Design


def _base(**kw) -> Design:
    d = Design(
        outcome="y",
        key=["k"],
        controls=["c1"],
        fe=["id", "year"],
        cluster="id",
    )
    for k, v in kw.items():
        setattr(d, k, v)
    return d


# --------------------------------------------------------------- 稳健性清单


def test_robust_specs_keeps_order_and_fills_defaults():
    d = _base(
        robust=[
            {"kind": "winsor"},
            {"kind": "lag"},  # order 缺省应补 1
            {"kind": "replace_key", "var": "k2"},
        ]
    )
    specs = d.robust_specs()
    assert [s["kind"] for s in specs] == ["winsor", "lag", "replace_key"]
    assert specs[1]["order"] == 1
    assert specs[2]["var"] == "k2"


def test_robust_specs_drops_incomplete_items():
    """换了指标却没选列、缩短区间却没给年份——这些半成品不能进估计清单。"""
    d = _base(
        robust=[
            {"kind": "replace_key"},  # 没有 var
            {"kind": "subsample_year"},  # 没有年份
            {"kind": "iv"},  # 没有工具变量
            {"kind": "winsor"},
        ]
    )
    assert [s["kind"] for s in d.robust_specs()] == ["winsor"]


def test_robust_specs_merges_alt_outcome_into_one_item():
    """替换因变量在旧接口里是单独字段，不能与 robust 里的同名项重复成两列。"""
    d = _base(alt_outcome="y2", robust=[{"kind": "alt", "var": "y3"}])
    alts = [s for s in d.robust_specs() if s["kind"] == "alt"]
    assert len(alts) == 1
    assert alts[0]["var"] == "y3"


def test_robust_kinds_cover_the_four_asked_for():
    """用户点名要的四类（换核心变量、滞后、缩短区间、2SLS）必须有。"""
    for kind in ("replace_key", "lag", "subsample_year", "iv"):
        assert kind in ROBUST_KINDS


# --------------------------------------------------------------- 异质性清单


def test_het_specs_defaults_mode_to_auto():
    d = _base(het=[{"var": "soe"}, {"var": "size", "mode": "median"}])
    specs = d.het_specs()
    assert specs[0]["mode"] == "auto"
    assert specs[1]["mode"] == "median"


def test_het_specs_rejects_unknown_mode():
    """前端传了不认识的切法就退回 auto，而不是让估计脚本抛 KeyError。"""
    d = _base(het=[{"var": "soe", "mode": "quartile"}])
    assert d.het_specs()[0]["mode"] == "auto"
    # HET_MODES 只登记"显式切法"，auto 是缺省语义，不进去
    assert set(HET_MODES) == {"binary", "median", "mean", "cut", "values"}


def test_het_specs_keeps_all_multi_values():
    """东/中/西 三组不能被截成两个，否则异质性表会丢掉一组。"""
    d = _base(het=[{"var": "地区", "mode": "values", "values": ["东部", "中部", "西部"]}])
    spec = d.het_specs()[0]
    assert spec["mode"] == "values"
    assert spec["values"] == ["东部", "中部", "西部"]
    assert spec["labels"] == ["东部", "中部", "西部"]


def test_het_specs_falls_back_to_legacy_groups():
    d = _base(groups=["soe"])
    assert [s["var"] for s in d.het_specs()] == ["soe"]


# ------------------------------------------------------------------- DID


def test_did_spec_disabled_by_default():
    assert _base().did_spec["enabled"] is False


def test_did_spec_clamps_window_and_placebo():
    d = _base(did={"enabled": True, "treat": "pilot", "policy_year": 2013,
                   "event_window": 99, "placebo": 100000})
    spec = d.did_spec
    assert spec["treat"] == "pilot"
    assert 1 <= spec["event_window"] <= 10
    assert spec["placebo"] <= 500


def test_did_without_treat_is_a_validation_problem():
    d = _base(did={"enabled": True, "policy_year": 2013})
    assert any("处理组" in p for p in d.validate())


# --------------------------------------------------------------- 列名汇总


def test_columns_collects_every_referenced_column():
    """校验缺列时要把中介、工具变量、处理组列一起查，否则跑到估计阶段才炸。"""
    d = _base(
        mediators=["m"],
        het=[{"var": "soe"}],
        robust=[{"kind": "replace_key", "var": "k2"}, {"kind": "iv", "var": "z"}],
        did={"enabled": True, "treat": "pilot", "policy_year": 2013},
    )
    names = {c for c, _ in d.columns()}
    assert {"y", "k", "c1", "id", "year", "m", "soe", "k2", "z", "pilot"} <= names


def test_mediator_equal_to_key_is_invalid():
    d = _base(mediators=["k"])
    assert any("中介" in p for p in d.validate())


# ------------------------------------------------------------ 报告的坑


def test_pv_keeps_zero_p_value():
    """0.0 是合法 p 值；写成 ``pval(...) or 1`` 会把它变成 1，结论直接翻面。"""
    from econlab.report.manuscript_generic import Paper

    class R:
        def pval(self, spec, term="key"):
            return 0.0

    class P(Paper):
        def __init__(self):
            pass

        results = R()

    assert P().pv("T2_c1") == 0.0


def test_fix_quotes_pairs_straight_quotes():
    from econlab.report.manuscript_generic import fix_quotes

    assert "“把 X 当作外生”" in fix_quotes('"把 X 当作外生"')
    # 落单的引号不许变成第二个右引号
    assert fix_quotes('他说"好').count("”") <= 1


def test_title_falls_back_to_design():
    from econlab.report.manuscript_generic import DEFAULT_TITLE, Paper, _title
    from econlab.study import Study

    class P(Paper):
        def __init__(self):
            pass

        plan = {"key": ["合作研发"], "outcome": "创新质量", "fe": ["企业编号", "年份"]}
        info = {"year_min": 2008, "year_max": 2016}

    title = _title(P(), Study())
    assert "合作研发" in title and "创新质量" in title
    assert title != DEFAULT_TITLE

    # 用户自己写了标题就不该被覆盖
    assert _title(P(), Study(title="我的题目")) == "我的题目"
