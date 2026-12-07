"""表注必须和表体一起被居中盒子包住，否则注释会掉回页面左边距。

背景：模板原来把 ``adjustbox{...,center}`` 只套在 ``tabular`` 外面，``tablenotes``
留在盒子外。结果是表体被推到版心中央、表注仍按正文左边距起排，两者左边缘错开。
threeparttable 确实把表注宽度设成了表格宽度，但它不会跟着 adjustbox 一起居中。
"""
from __future__ import annotations

import pathlib

from econlab.report.tables import (
    ColumnData,
    render_iv_tests_table,
    render_regression_table,
    render_summary_table,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _result():
    return {
        "table_id": "T1",
        "n": 3000,
        "n_clusters": 300,
        "r2_within": 0.16,
        "terms": {"did": {"coef": 1.0, "se": 0.1, "p": 0.01, "matched": ["treat:post"], "status": "ok"}},
        "fingerprint": {"fe": ["id", "year"]},
    }


def _assert_notes_share_centered_box(tex: str) -> None:
    bo = tex.index(r"\begin{adjustbox}{max width=\textwidth,center}")
    to = tex.index(r"\begin{threeparttable}")
    tab = tex.index(r"\begin{tabular}")
    notes = tex.index(r"\begin{tablenotes}")
    tc = tex.index(r"\end{threeparttable}")
    bc = tex.index(r"\end{adjustbox}")
    # 关键：adjustbox 必须包住整个 threeparttable，tabular 与 tablenotes 都在里面
    assert bo < to < tab < notes < tc < bc


def test_regression_summary_and_iv_tables_align_notes():
    cases = [
        render_regression_table("T1", "基准回归", [ColumnData("c1", "双向 FE", _result())]).tex,
        render_summary_table("T1", "描述性统计", [], note="单位说明").tex,
        render_iv_tests_table(
            "T4s", "识别检验",
            {"anderson_lm": 12.3, "anderson_p": 0.001, "anderson_df": 1, "n": 3000,
             "cd_f": 15.1, "cd_p": 0.001, "cd_df1": 1, "cd_df2": 2998,
             "first_stage_f": 14.9, "n_instr": 1},
            note="临界值说明",
        ).tex,
    ]
    for tex in cases:
        _assert_notes_share_centered_box(tex)


def test_no_template_left_with_adjustbox_inside_threeparttable():
    """静态兜底：所有表格模板（含 manuscript 里手写的 T5）都用同一套嵌套。"""
    for rel in ("src/econlab/report/tables.py", "src/econlab/report/manuscript_generic.py"):
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        box_o = [i for i, l in enumerate(lines) if r"\begin{adjustbox}{max width=\textwidth,center}" in l]
        tpt_o = [i for i, l in enumerate(lines) if r"\begin{threeparttable}" in l]
        tpt_c = [i for i, l in enumerate(lines) if r"\end{threeparttable}" in l]
        box_c = [i for i, l in enumerate(lines) if r"\end{adjustbox}" in l]
        assert box_o, f"{rel}: 没有找到居中盒子"
        assert len(box_o) == len(tpt_o) == len(tpt_c) == len(box_c), f"{rel}: 环境没有成对"
        for bo, to, tc, bc in zip(box_o, tpt_o, tpt_c, box_c):
            assert bo < to < tc < bc, f"{rel}:{bo + 1} 表注又会掉出居中盒子"
