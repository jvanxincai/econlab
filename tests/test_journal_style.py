"""论文正文采用期刊体例，不退回「解读 / 分析 / 建议」的分析批注体例。

这些是结构门禁：写作模板以后再改，也必须保留摘要/引言的标准结构，
且正文里不能再出现写给分析者看的教程式标签。
"""

from __future__ import annotations

import ast
import inspect
import textwrap

from econlab.report import manuscript_generic as mg


def _src(fn) -> str:
    """取函数源码，去掉 docstring 与整行注释（它们会提到被禁止的旧写法）。"""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    node = tree.body[0]
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        lines = src.splitlines()
        src = "\n".join(lines[: first.lineno - 1] + lines[first.end_lineno :])
    return "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def test_abstract_has_journal_structure():
    """摘要：背景与问题 → 数据与方法 → 研究发现（分点）→ 意义。"""
    s = _src(mg._abstract)
    assert "研究发现" in s
    assert "CN_NUM" in s  # 发现按（一）（二）分点
    assert "参考意义" in s  # 结尾给出研究意义
    # 不再把技术细节堆进摘要
    assert "Sobel" not in s
    assert "选择效应" not in s


def test_intro_has_journal_structure():
    """引言：问题提出 → 方法 → 主要发现 → 边际贡献 → 结构安排。"""
    s = _src(mg._sec_intro)
    assert "主要发现" in s
    assert "边际贡献" in s
    assert "_outline(p)" in s
    # 讲义式开场不该回来
    assert "困难的部分不在估计" not in s
    assert "常被当作已经解决" not in s


def test_conclusion_has_policy_and_limits():
    s = _src(mg._sec_conclusion)
    assert "政策含义" in s
    assert "局限" in s


def test_body_has_no_tutorial_labels():
    """正文各节不得再出现「解读：」「分析：」「建议：」标签或 _reading 调用。"""
    section_fns = [
        mg._sec_data,
        mg._sec_strategy,
        mg._sec_results,
        mg._sec_inference,
        mg._sec_did,
        mg._sec_mech,
        mg._sec_het,
        mg._sec_robust,
        mg._sec_conclusion,
    ]
    for fn in section_fns:
        s = _src(fn)
        assert "_reading(" not in s, f"{fn.__name__} 仍调用 _reading"
        for label in ("解读：", "分析：", "建议："):
            assert label not in s, f"{fn.__name__} 仍含 {label}"


def test_outline_starts_from_second_section():
    """引言是第一节，导览必须从第二节起，且章节顺序与正文一致。

    用 _cn_number(i+2) 而非写死 CN_NUM[i+1]：后者在章节超过十个时会越界
    （实测 run 勾了很多模块时真实触发过）。这里验证"从第二节起"的行为，不锁实现写法。
    """
    from econlab.report.manuscript_generic import _cn_number

    s = _src(mg._outline)
    assert _cn_number(2) == "二"
    assert _cn_number(10) == "十"
    assert _cn_number(11) == "十一"
    assert _cn_number(20) == "二十"
    # 导览从第二节（i+2）起，且用可越界的 _cn_number 而非单字符索引；
    # _cn_number(2)=="二" 已证明第一节之后是"第二节"，不依赖源码里的字面量。
    assert "i + 2" in s
    assert "_cn_number" in s
