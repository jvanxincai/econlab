"""反 AI 腔写作层测试：移植规则必须可判定、可解释、可回退。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.study import Study  # noqa: E402
from econlab.writing import audit, format_findings, guard  # noqa: E402
from econlab.writing.integrate import (  # noqa: E402
    clean_empty_refs, dedupe_itemize_significance, escape_bare_percent,
    move_keywords_to_end, strip_formulaic_openers,
)
from econlab.writing.writer import (  # noqa: E402
    STYLE_RULES, _numerically_present, _unit_violation,
)


def test_audit_catches_ai_tells():
    text = (
        "近年来，合作研发与创新质量之间的关系是评估创新政策效果的重要经验问题。"
        "准确识别二者关联，不仅有助于厘清决定因素，也为政策制定提供直接依据。"
        "综上所述，本文的贡献在于构建一个完全透明的研究框架。"
    )
    r = audit(text)
    kinds = {f["check"] for f in r["findings"]}
    assert "ai_tell" in kinds, r["findings"]
    assert r["score"] < 100


def test_numerically_equal_decimal_not_treated_as_dropped():
    """0.010 写成 0.01、0.250 写成 -0.25 是数值相等的书写规范化，不算数字丢失。"""
    assert _numerically_present("0.010", "标准误 0.01）")
    assert _numerically_present("0.010", "标准误 0.0100）")
    assert _numerically_present("0.250", "系数为 -0.25")
    assert not _numerically_present("0.010", "标准误 0.020）")


def test_abstract_keyword_block_moved_to_end_deterministically():
    """LLM 把关键词挪到段落中间时，整合层确定性归位，而非回退整节。"""
    kw = r"\vspace{0.6em}" + "\n" + r"\noindent\textbf{关键词：}合作研发；固定效应"
    moved = "研究发现条件正相关。\n\n" + kw + "\n\n异质性分析显示方向性差异。\n"
    out = move_keywords_to_end(moved)
    assert out.rstrip().endswith(kw), out
    assert out.index("异质性") < out.index("关键词"), out
    # 已在末尾则不变
    already = "研究发现条件正相关。\n\n异质性分析显示差异。\n\n" + kw + "\n"
    assert move_keywords_to_end(already).strip() == already.strip()


def test_unit_word_hallucination_detected():
    main = "样本包含2500家企业，标准误在企业编号层面聚类。"
    assert _unit_violation("样本包含2500个家庭在2008年的数据。", main, ["企业编号"]) == "家庭"
    assert _unit_violation("样本包含2500家企业。", main, ["企业编号"]) is None
    # 设计本身就是家庭面板时合法
    assert _unit_violation("样本包含2500个家庭。", "2500个家庭", ["家庭编号"]) is None


def test_dedupe_itemize_significance():
    line = r"\item 缩尾：系数 0.250***，在 1\% 的水平上显著，在 1\% 的水平上显著"
    out = dedupe_itemize_significance(line)
    assert out.count(r"在 1\% 的水平上显著") == 1, out
    assert "0.250***" in out
    once = r"\item 替换因变量：系数 0.156***，在 1\% 的水平上显著"
    assert dedupe_itemize_significance(once) == once


def test_audit_catches_unbacked_claim():
    r = audit("合作研发是影响创新质量的重要因素。")
    assert any(f["check"] == "claim_evidence" and "重要因素" in f["message"] for f in r["findings"])


def test_audit_accepts_evidence_bound_claim():
    r = audit("合作研发的系数为 0.252，在 1% 水平上显著，与创新质量正相关。")
    assert not any(f["check"] == "claim_evidence" for f in r["findings"]), r["findings"]


def test_format_findings_is_compact():
    r = audit("综上所述，这是一个重要的经验问题。")
    s = format_findings(r["findings"], limit=2)
    assert s and "\n" in s
    assert "建议" in s


def test_bare_percent_is_escaped_but_comments_are_kept():
    text = "Bootstrap 的 95% 置信区间为 [0.06, 0.07]。\n% 这是 LaTeX 注释\n已经转义 5\\% 水平。"
    out = escape_bare_percent(text)
    assert "95\\% 置信区间" in out
    assert "5\\% 水平" in out
    assert "\n% 这是 LaTeX 注释" in out


def test_empty_reference_parentheses_are_removed():
    text = "核心系数为 0.252（表号见 ），约承担 26.5\\%（计算依据见 ）。"
    assert clean_empty_refs(text) == "核心系数为 0.252，约承担 26.5\\%。"


def test_style_rules_require_no_mechanical_closure():
    assert "不写机械闭环句" in STYLE_RULES
    assert "动词强度匹配证据" in STYLE_RULES


def test_guard_reports_anti_ai_score(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "T2_c1.json").write_text(json.dumps({
        "terms": {"key": {"coef": 0.193, "se": 0.016, "p": 0.001}},
        "n": 14400,
    }), encoding="utf-8")
    tex = (
        "\\title{测试}\n\\author{演示数据}\n\\begin{document}\n"
        "近年来，这是一个重要经验问题。综上所述，本文的贡献在于提供直接依据。\n"
        "\\end{document}"
    )
    r = guard(tex, results, Study(data_source="synthetic"))
    assert "ai_tell_score" in r
    assert any(f["check"] == "ai_tell" for f in r["findings"])
    assert r["checks"]["anti_ai"] is False
    # 反 AI 发现是 medium，不阻塞论文构建（只报告、不误杀确定性模板）
    assert r["ok"] is True


def test_strip_formulaic_openers_removes_transitions_only():
    """句首的公式化过渡词必须被去掉，句子内容一字不动。"""
    src = (
        "综上，基准结论对极端值处理是稳健的。\n"
        "由此可见，机制渠道承担了总效应的 26.5%。\n"
        "值得注意的是，滞后一期系数方向与基准相反。\n"
        "普通句子不应被改动。\n"
    )
    out = strip_formulaic_openers(src)
    assert "综上，" not in out
    assert "由此可见，" not in out
    assert "值得注意的是，" not in out
    # 数字与结论内容完整保留
    assert "26.5%" in out
    assert "滞后一期系数方向与基准相反" in out
    assert "普通句子不应被改动。" in out


def test_strip_formulaic_openers_keeps_mid_sentence_words():
    """只在句首生效，正文中出现的「综上」不能被误删。"""
    src = "该结论与前文综述的内容综上来看是一致的。"
    assert strip_formulaic_openers(src) == src


def test_strip_formulaic_openers_removes_transitions_only():
    """句首的公式化过渡词必须被去掉，句子内容一字不动。"""
    src = (
        "综上，基准结论对极端值处理是稳健的。\n"
        "由此可见，机制渠道承担了总效应的 26.5%。\n"
        "值得注意的是，滞后一期系数方向与基准相反。\n"
        "普通句子不应被改动。\n"
    )
    out = strip_formulaic_openers(src)
    assert "综上，" not in out
    assert "由此可见，" not in out
    assert "值得注意的是，" not in out
    # 数字与结论内容完整保留
    assert "26.5%" in out
    assert "滞后一期系数方向与基准相反" in out
    assert "普通句子不应被改动。" in out


def test_strip_formulaic_openers_keeps_mid_sentence_words():
    """只在句首生效，正文中出现的「综上」不能被误删。"""
    src = "该结论与前文综述的内容综上来看是一致的。"
    assert strip_formulaic_openers(src) == src
