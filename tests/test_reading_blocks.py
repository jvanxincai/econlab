"""图表下方的「解读 / 分析 / 建议」三段：结构固定，缺一段就不该出现空标题。"""

from __future__ import annotations

from econlab.report.manuscript_generic import _WEB_ANALYSIS, _plain_tex, _reading, _tab


def test_reading_has_three_labelled_parts_in_order():
    text = _reading("表上的数", "这些数的含义", "下一步做什么")
    assert text.count("\\noindent\\textbf{") == 3
    assert text.index("解读") < text.index("分析") < text.index("建议")
    for body in ("表上的数", "这些数的含义", "下一步做什么"):
        assert body in text


def test_reading_skips_empty_parts():
    """某张表只有解读、没有建议时，不能留下一个空的「建议：」。"""
    text = _reading("只有解读")
    assert "解读" in text
    assert "建议" not in text and "分析" not in text
    assert text.count("\\textbf{") == 1


def test_reading_is_plain_latex_paragraphs():
    text = _reading("a", "b", "c")
    # 不要引入新环境：模板里没有定义 reading 环境，编译会直接失败
    assert "\\begin{" not in text
    assert text.count("\\noindent") == 3


def test_plain_tex_strips_markup_for_the_web():
    """网页「图表」页拿到的是纯文本：不能有 \\ref、\\num、$、花括号。"""
    raw = (
        "表~\\ref{tab:T4s} 与图~\\ref{fig:F1} 一起看：$R^2 = 0.091$，"
        "统计量为 \\num{1328.2}，占比 10\\%——注意 \\textbf{这一点}。"
    )
    out = _plain_tex(raw)
    for bad in ("\\", "$", "{", "}"):
        assert bad not in out, (bad, out)
    assert "该表" in out and "该图" in out
    assert "1328.2" in out and "10%" in out
    assert "R²" in out
    # \ref 被替换后会留下"该表 与图 一起看"这样的缝，中文之间不该有空格
    assert "该表与该图一起看" in out
    assert "  " not in out


def test_tab_registers_analysis_for_the_web():
    _WEB_ANALYSIS.clear()
    marker = _tab("T1", "这里是一段分析")
    assert marker == "%%T1%%"
    assert _WEB_ANALYSIS["T1"] == "这里是一段分析"
    # 空文本不登记：宁可没有，也不要一张空白的「分析：」
    _tab("T2", "")
    assert "T2" not in _WEB_ANALYSIS
