"""Booktabs rendering with a machine-readable sidecar.

Every number that reaches the PDF is also written to ``tables/<tid>.values.json``
with the exact float and the claim id, so the verifier can assert "the number in
the PDF equals the number in results/" without parsing LaTeX.

Three layouts are supported, because a real empirical paper needs all three:

* :func:`render_regression_table` -- coefficient over (standard error), one row
  pair per term, then fixed-effect / N / cluster / R2 rows. Used for T2, T3, T5,
  T6, T7 and the event study in T4.
* :func:`render_descriptive_table` -- mean, sd, group means, difference, t.
* :func:`render_event_study_table` -- the regression layout plus an explicit base
  period row, because "k = -1 is omitted" needs to be visible in the table.

Layout trap worth remembering: cells are joined with ``&``. Joining with newlines
silently produces a one-cell table that still compiles, so the row shape is
asserted in the tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

STARS = ((0.01, "***"), (0.05, "**"), (0.10, "*"))

SE_NOTE = "括号内为聚类稳健标准误；$^{*}p<0.10$，$^{**}p<0.05$，$^{***}p<0.01$。"

FE_LABELS = {
    "id": "个体固定效应",
    "city": "城市固定效应",
    "year": "年份固定效应",
    "region": "地区固定效应",
    "region^year": "地区×年份固定效应",
    "city^year": "城市×年份固定效应",
}
FE_ORDER = ["id", "city", "year", "region", "region^year", "city^year"]


def tex_text(text: str) -> str:
    """Escape the characters that would silently eat a table row or cell.

    ``%`` is the dangerous one: an unescaped percent starts a comment, the row
    ends mid-cell, and LaTeX reports "Misplaced \\noalign" three lines later.
    ``_`` matters just as much in practice, because real datasets name columns
    like ``Coop_Corp_yes``: in text mode that is a subscript, so LaTeX stops
    with "Missing $ inserted" on the first table that prints the raw name.
    """
    import re

    out = str(text)
    # 已经转义过的 \_ 跳过，避免 \\_ 这种二次转义
    out = re.sub(r"(?<!\\)_", r"\\_", out)
    for ch in ("%", "&", "#"):
        out = out.replace(ch, "\\" + ch) if "\\" + ch not in out else out
    return out


@dataclass
class ColumnData:
    col_id: str
    label: str
    result: dict[str, Any]


@dataclass
class TableRender:
    tex: str
    values: dict[str, Any]
    claim_ids: list[str] = field(default_factory=list)
    layout: dict[str, Any] = field(default_factory=dict)


def stars(p: float | None) -> str:
    if p is None:
        return ""
    for threshold, mark in STARS:
        if p < threshold:
            return f"$^{{{mark}}}$"
    return ""


def fmt(value: float | None, digits: int = 3) -> str:
    """LaTeX-safe number; siunitx owns the glyphs."""
    if value is None:
        return "--"
    return f"\\num{{{value:.{digits}f}}}"


def fmt_int(value: int | None) -> str:
    return "--" if value is None else f"\\num{{{int(value)}}}"


def claim_id(table_id: str, col_id: str, term_id: str) -> str:
    return f"C_{table_id}_{col_id}_{term_id}"


def _fe_of(col: ColumnData) -> list[str]:
    extra = col.result.get("extra") or {}
    fe = extra.get("fe") or (col.result.get("fingerprint") or {}).get("fe") or []
    return [str(x) for x in fe]


def _weights_of(col: ColumnData) -> str | None:
    return (col.result.get("extra") or {}).get("weights")


def _env(
    table_id: str,
    caption: str,
    columns: Sequence[ColumnData],
    body: list[str],
    *,
    label: str | None,
    note: str,
    spec: str,
    notes_width: int,
) -> str:
    header = "        & " + " & ".join(tex_text(c.label) for c in columns) + r" \\"
    notes = (
        r"        \begin{tablenotes}[flushleft]\footnotesize"
        + "\n"
        + r"        \item 注："
        + tex_text(note)
        + "\n        \\end{tablenotes}"
    )
    # 列一多（基准四列 + 稳健性七八列）就一定顶出版心：先缩字号，再让 adjustbox
    # 在必要时按 \textwidth 横向缩放，最后才轮到"裁掉最右边一列"——那是最糟的结果。
    # adjustbox 默认把内容靠左放（外面写了 \centering 也没用，实测表格整体左移半个版心），
    # 必须显式加 center 键，表格才会真正居中。
    size = "footnotesize" if len(columns) <= 4 else ("scriptsize" if len(columns) <= 6 else "tiny")
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"    \centering",
            f"    \\{size}",
            r"    \setlength{\tabcolsep}{4pt}",
            f"    \\caption{{{tex_text(caption)}}}",
            f"    \\label{{{label or ('tab:' + table_id)}}}",
            r"    \begin{adjustbox}{max width=\textwidth,center}",
            r"    \begin{threeparttable}",
            f"    \\begin{{tabular}}{{{spec}}}",
            r"        \toprule",
            header,
            r"        \midrule",
            "\n".join(body),
            r"        \bottomrule",
            r"    \end{tabular}",
            notes,
            r"    \end{threeparttable}",
            r"    \end{adjustbox}",
            r"\end{table}",
        ]
    )


def render_regression_table(
    table_id: str,
    caption: str,
    columns: list[ColumnData],
    *,
    term_labels: dict[str, str] | None = None,
    term_order: Sequence[str] | None = None,
    note: str = "",
    digits: int = 3,
    label: str | None = None,
    show_fe: bool = True,
    show_cluster: bool = True,
    show_r2: bool = True,
    extra_rows: Iterable[tuple[str, Sequence[str]]] = (),
    row_hooks: dict[str, Sequence[tuple[str, Sequence[str]]]] | None = None,
    fe_rows: Sequence[tuple[str, Sequence[str]]] = (),
    se_note: str = SE_NOTE,
) -> TableRender:
    if not columns:
        raise ValueError(f"{table_id}: no columns")

    term_labels = term_labels or {}
    order = list(term_order) if term_order else list(columns[0].result.get("terms", {}).keys())

    values: dict[str, Any] = {table_id: {}}
    claim_ids: list[str] = []
    body: list[str] = []
    layout_terms: list[dict[str, str]] = []

    for term_id in order:
        present = [
            c for c in columns if ((c.result.get("terms") or {}).get(term_id) or {}).get("coef") is not None
        ]
        if not present:
            continue  # absorbed by a fixed effect in every column -- not a row
        label_txt = tex_text(term_labels.get(term_id) or term_id.replace("_", r"\_"))
        top = [label_txt]
        bottom = [""]
        row_values: dict[str, Any] = {}
        for col in columns:
            row = (col.result.get("terms") or {}).get(term_id) or {}
            coef = row.get("coef")
            if coef is None:
                top.append("")
                bottom.append("")
                continue
            top.append(f"{fmt(coef, digits)}{stars(row.get('p'))}")
            se = row.get("se")
            bottom.append(f"({fmt(se, digits)})" if se is not None else "")
            cid = claim_id(table_id, col.col_id, term_id)
            claim_ids.append(cid)
            row_values[col.col_id] = {
                "claim_id": cid,
                "value": coef,
                "se": se,
                "p": row.get("p"),
                "ci_lo": row.get("ci_lo"),
                "ci_hi": row.get("ci_hi"),
                "digits": digits,
            }
        layout_terms.append({"id": term_id, "label": label_txt})
        values[table_id][term_id] = row_values
        body.append("        " + " & ".join(top) + r" \\")
        body.append("        " + " & ".join(bottom) + r" \\")
        body.append(r"        \addlinespace[3pt]")
        for hook_label, hook_cells in (row_hooks or {}).get(term_id, ()):
            body.append("        " + " & ".join([hook_label, *hook_cells]) + r" \\")
            body.append(r"        \addlinespace[3pt]")

    body.append(r"        \midrule")

    def plain(title: str, cells: Sequence[str]) -> None:
        body.append("        " + " & ".join([title, *cells]) + r" \\")

    if show_fe:
        if fe_rows:
            for title, cells in fe_rows:
                plain(title, cells)
        else:
            flags = [_fe_of(c) for c in columns]
            for fe in FE_ORDER:
                if any(fe in f for f in flags):
                    plain(
                        FE_LABELS.get(fe, fe),
                        [r"\checkmark" if fe in f else "" for f in flags],
                    )
            if any(_weights_of(c) for c in columns):
                plain("人口加权", [r"\checkmark" if _weights_of(c) else "" for c in columns])

    plain("观测数", [fmt_int(c.result.get("n")) for c in columns])
    if show_cluster and any(c.result.get("n_clusters") for c in columns):
        plain("聚类数", [fmt_int(c.result.get("n_clusters")) for c in columns])
    if show_r2:
        fe_flags = [_fe_of(c) for c in columns]
        if any(not f for f in fe_flags):
            plain(
                r"$R^2$",
                [fmt((c.result.get("extra") or {}).get("r2"), 3) if not _fe_of(c) else "" for c in columns],
            )
        if any(c.result.get("r2_within") is not None and _fe_of(c) for c in columns):
            plain(
                r"组内 $R^2$",
                [fmt(c.result.get("r2_within"), 3) if _fe_of(c) else "" for c in columns],
            )

    for title, cells in extra_rows:
        plain(title, cells)

    tex = _env(
        table_id,
        caption,
        columns,
        body,
        label=label,
        note=tex_text(se_note) + (" " + tex_text(note) if note else ""),
        spec="l" + "c" * len(columns),
        notes_width=len(columns),
    )
    layout = {
        "table_id": table_id,
        "caption": caption,
        "kind": "regression",
        "columns": [{"col_id": c.col_id, "label": c.label} for c in columns],
        "terms": layout_terms,
    }
    return TableRender(tex=tex, values=values, claim_ids=claim_ids, layout=layout)


def render_descriptive_table(
    table_id: str,
    caption: str,
    rows: list[dict[str, Any]],
    *,
    label: str | None = None,
    note: str = "",
    digits: int = 3,
) -> TableRender:
    """均值 / 标准差 / 分组均值 / 差值 / t 值。"""
    columns = ["变量", "全样本均值", "标准差", "处理组", "对照组", "差值", "t 值"]
    body: list[str] = []
    values: dict[str, Any] = {table_id: {}}

    for row in rows:
        cells = [
            str(row.get("var", "")),
            fmt(row.get("mean"), digits),
            fmt(row.get("sd"), digits),
            fmt(row.get("mean_treat"), digits),
            fmt(row.get("mean_ctrl"), digits),
            fmt(row.get("diff"), digits),
            fmt(row.get("t"), 2),
        ]
        body.append("        " + " & ".join(cells) + r" \\")
        values[table_id][str(row.get("code") or row.get("var"))] = {
            "var": row.get("var"),
            "code": row.get("code"),
            "mean": row.get("mean"),
            "sd": row.get("sd"),
            "mean_treat": row.get("mean_treat"),
            "mean_ctrl": row.get("mean_ctrl"),
            "diff": row.get("diff"),
            "t": row.get("t"),
            "n": row.get("n"),
        }

    body.append(r"        \midrule")
    n_obs = rows[0].get("n") if rows else None
    body.append("        " + " & ".join(["观测数", fmt_int(n_obs), "", "", "", "", ""]) + r" \\")

    header_tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \footnotesize",
            r"    \setlength{\tabcolsep}{5pt}",
            f"    \\caption{{{tex_text(caption)}}}",
            f"    \\label{{{label or ('tab:' + table_id)}}}",
            r"    \begin{adjustbox}{max width=\textwidth,center}",
            r"    \begin{threeparttable}",
            r"    \begin{tabular}{lcccccc}",
            r"        \toprule",
            "        " + " & ".join(columns) + r" \\",
            r"        \midrule",
            "\n".join(body),
            r"        \bottomrule",
            r"    \end{tabular}",
            r"        \begin{tablenotes}[flushleft]\footnotesize",
            r"        \item 注：" + tex_text(note),
            r"        \end{tablenotes}",
            r"    \end{threeparttable}",
            r"    \end{adjustbox}",
            r"\end{table}",
        ]
    )
    layout = {
        "table_id": table_id,
        "caption": caption,
        "kind": "descriptive",
        "columns": [{"col_id": c, "label": c} for c in columns],
        "terms": [],
    }
    return TableRender(tex=header_tex, values=values, claim_ids=[], layout=layout)


def render_summary_table(
    table_id: str,
    caption: str,
    rows: list[dict[str, Any]],
    *,
    label: str | None = None,
    note: str = "",
    digits: int = 3,
    group_labels: tuple[str, str] | None = None,
) -> TableRender:
    """通用描述统计：变量 / 观测数 / 均值 / P25 / P75 / 标准差 / 最大值 / 最小值。

    列是**固定**的八列，不随有没有分组变量而变：描述统计表的作用是让人一眼看清每个
    变量的分布，塞进两组均值、差值与 t 值之后，八列变十一列，一定顶出版心、字号被压到
    tiny。分组比较仍然算（写进 values 供正文引用），只是不再占这张表的列。
    ``group_labels`` 参数保留是为了不改调用方签名。
    """
    head = ["变量", "观测数", "均值", "P25", "P75", "标准差", "最大值", "最小值"]
    body: list[str] = []
    values: dict[str, Any] = {table_id: {}}
    for row in rows:
        cells = [
            tex_text(str(row.get("var", ""))),
            fmt_int(row.get("n")),
            fmt(row.get("mean"), digits),
            fmt(row.get("p25"), digits),
            fmt(row.get("p75"), digits),
            fmt(row.get("sd"), digits),
            fmt(row.get("max"), digits),
            fmt(row.get("min"), digits),
        ]
        body.append("        " + " & ".join(cells) + r" \\")
        values[table_id][str(row.get("code") or row.get("var"))] = {
            "var": row.get("var"),
            "code": row.get("code"),
            **{
                k: row.get(k)
                for k in ("n", "mean", "sd", "min", "p25", "p50", "p75", "max", "mean_g1", "mean_g0", "diff", "t")
            },
        }

    spec = "l" + "r" * (len(head) - 1)
    header_tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \footnotesize",
            r"    \setlength{\tabcolsep}{5pt}",
            f"    \\caption{{{tex_text(caption)}}}",
            f"    \\label{{{label or ('tab:' + table_id)}}}",
            r"    \begin{adjustbox}{max width=\textwidth,center}",
            r"    \begin{threeparttable}",
            f"    \\begin{{tabular}}{{{spec}}}",
            r"        \toprule",
            "        " + " & ".join(tex_text(h) for h in head) + r" \\",
            r"        \midrule",
            "\n".join(body),
            r"        \bottomrule",
            r"    \end{tabular}",
            r"        \begin{tablenotes}[flushleft]\footnotesize",
            r"        \item 注：" + tex_text(note),
            r"        \end{tablenotes}",
            r"    \end{threeparttable}",
            r"    \end{adjustbox}",
            r"\end{table}",
        ]
    )
    layout = {
        "table_id": table_id,
        "caption": caption,
        "kind": "summary",
        "columns": [{"col_id": c, "label": c} for c in head],
        "terms": [],
    }
    return TableRender(tex=header_tex, values=values, claim_ids=[], layout=layout)


def render_mech_tests(
    table_id: str,
    caption: str,
    rows: list[dict[str, Any]],
    *,
    label: str | None = None,
    note: str = "",
    digits: int = 4,
) -> TableRender:
    """中介效应的检验统计量：一列一个中介变量，一行一个统计量。

    回归表（T6a/T6b）回答"三步法每步的系数是多少"，这张表回答"间接效应到底显不显著"：
    Sobel、Goodman（减 $s_a^2s_b^2$）、Aroian（加 $s_a^2s_b^2$）三个解析近似，
    再加一个按聚类层级重抽的 Bootstrap 置信区间。四者并列，是因为它们经常给出不同答案。
    """
    head = ["项目"] + [tex_text(str(r.get("mediator", ""))) for r in rows]
    body: list[str] = []
    values: dict[str, Any] = {table_id: {}}

    def put(key: str, title: str, cells: list[str]) -> None:
        body.append("        " + " & ".join([title, *cells]) + r" \\")
        values[table_id][key] = {
            str(r.get("mediator", i)): r.get(key) for i, r in enumerate(rows)
        }

    def col(key: str, digits_=digits) -> list[str]:
        return [fmt(r.get(key), digits_) for r in rows]

    put("c", "总效应 $c$", col("c"))
    put("a", "路径 $a$：核心变量 $\\to$ 中介变量", col("a"))
    put("b", "路径 $b$：中介变量 $\\to$ 因变量", col("b"))
    put("c_prime", "直接效应 $c'$", col("c_prime"))
    body.append(r"        \midrule")
    put("indirect", "间接效应 $a \\times b$", col("indirect"))
    # 百分号在 LaTeX 里是注释符：{:.1%} 会输出裸 %，把行尾 \\ 一起注释掉，
    # 下一行的 \midrule 就成了 Misplaced \noalign。所以手动乘 100 再写 \%。
    put("share", "中介占比 $ab/c$", [f"{100 * r['share']:.1f}\\%" if r.get("share") is not None else "--" for r in rows])
    body.append(r"        \midrule")
    put("sobel_z", "Sobel $z$", col("sobel_z"))
    put("sobel_p", "Sobel $p$", [fmt(r.get("sobel_p"), 3) for r in rows])
    put("goodman_z", "Goodman $z$", col("goodman_z"))
    put("goodman_p", "Goodman $p$", [fmt(r.get("goodman_p"), 3) for r in rows])
    put("aroian_z", "Aroian $z$", col("aroian_z"))
    put("aroian_p", "Aroian $p$", [fmt(r.get("aroian_p"), 3) for r in rows])
    body.append(r"        \midrule")
    put("boot_se", "Bootstrap 标准误", col("boot_se"))
    put(
        "boot_ci",
        "Bootstrap 95\\% 置信区间",
        [
            f"[{fmt(r.get('boot_ci_lo'), digits)}, {fmt(r.get('boot_ci_hi'), digits)}]"
            if r.get("boot_ci_lo") is not None
            else "--"
            for r in rows
        ],
    )
    put("boot_p", "Bootstrap $p$", [fmt(r.get("boot_p"), 3) for r in rows])
    put("boot_reps", "重抽次数", [fmt_int(r.get("boot_reps")) for r in rows])
    put("n", "观测数", [fmt_int(r.get("n")) for r in rows])

    spec = "l" + "c" * len(rows)
    tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \footnotesize",
            r"    \setlength{\tabcolsep}{6pt}",
            f"    \\caption{{{tex_text(caption)}}}",
            f"    \\label{{{label or ('tab:' + table_id)}}}",
            r"    \begin{adjustbox}{max width=\textwidth,center}",
            r"    \begin{threeparttable}",
            f"    \\begin{{tabular}}{{{spec}}}",
            r"        \toprule",
            "        " + " & ".join(head) + r" \\",
            r"        \midrule",
            "\n".join(body),
            r"        \bottomrule",
            r"    \end{tabular}",
            r"        \begin{tablenotes}[flushleft]\footnotesize",
            r"        \item 注：" + tex_text(note),
            r"        \end{tablenotes}",
            r"    \end{threeparttable}",
            r"    \end{adjustbox}",
            r"\end{table}",
        ]
    )
    layout = {
        "table_id": table_id,
        "caption": caption,
        "kind": "mech_tests",
        "columns": [{"col_id": c, "label": c} for c in head],
        "terms": [],
    }
    return TableRender(tex=tex, values=values, claim_ids=[], layout=layout)


def event_label(term_id: str) -> str:
    """``ES_m3`` -> ``k = -3``; ``ES_p2`` -> ``k = 2``."""
    if term_id.startswith("ES_m"):
        return f"$k = -{int(term_id[4:])}$"
    if term_id.startswith("ES_p"):
        return f"$k = {int(term_id[4:])}$"
    return term_id


def render_event_study_table(
    table_id: str,
    caption: str,
    columns: list[ColumnData],
    *,
    base_term: str = "ES_m2",
    base_label: str = "$k = -1$（基准期）",
    note: str = "",
    label: str | None = None,
    digits: int = 3,
) -> TableRender:
    order = [t for t in columns[0].result.get("terms", {}) if t.startswith("ES_")]
    order.sort(key=lambda t: -int(t[4:]) if t.startswith("ES_m") else int(t[4:]))
    base_row = (base_label, ["0.000" for _ in columns])
    return render_regression_table(
        table_id,
        caption,
        columns,
        term_labels={t: event_label(t) for t in order},
        term_order=order,
        note=note,
        digits=digits,
        label=label,
        show_fe=True,
        show_cluster=True,
        show_r2=True,
        row_hooks={base_term: [base_row]},
    )


def _iv_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"\\num{{{value:.{digits}f}}}"


def _iv_p(value: float | None) -> str:
    if value is None:
        return "--"
    return "$<0.001$" if value < 0.001 else f"\\num{{{value:.3f}}}"


# Stock-Yogo (2005) 单内生变量、单工具、10% 最大 IV 偏差的临界值
CD_CRIT_10 = 16.38


def render_iv_tests_table(
    table_id: str,
    caption: str,
    diag: dict[str, Any],
    *,
    instrument: str = "",
    endogenous: str = "",
    first_stage_f: float | None = None,
    label: str | None = None,
    note: str = "",
) -> TableRender:
    """2SLS 的识别与弱工具检验：一行一个统计量，附判断。

    回归表（T4）只报 2SLS 的系数与标准误，读者据此无法判断"这个 2SLS 能不能用"。
    这张表补上三件事：方程是否可识别（Anderson 规范相关性 LM）、工具是否弱
    （Cragg–Donald Wald F）、过度识别约束是否成立（Sargan，恰好识别时不报）。
    """
    n = diag.get("n")
    k = int(diag.get("n_instr") or 1)
    lm = diag.get("anderson_lm")
    lm_df = diag.get("anderson_df") or k
    lm_p = diag.get("anderson_p")
    cd = diag.get("cd_f")
    cd_df2 = diag.get("cd_df2")
    cd_p = diag.get("cd_p")
    sargan = diag.get("sargan")
    sargan_df = diag.get("sargan_df")
    sargan_p = diag.get("sargan_p")

    if lm_p is None:
        ident = "p 值不可得，按统计量与自由度判断"
    elif lm_p < 0.05:
        ident = "可识别（拒绝不可识别）"
    elif lm_p < 0.10:
        ident = "勉强可识别（10\\% 水平）"
    else:
        ident = "不可识别：2SLS 不能用"

    if cd is None:
        weak = "多工具情形需用 ivreg2 复核"
    elif cd >= CD_CRIT_10:
        weak = "弱工具问题不严重"
    elif cd >= 10:
        weak = "存在弱工具风险"
    else:
        weak = "弱工具：系数偏差可能很大"

    rows: list[tuple[str, str, str, str, str]] = []
    if first_stage_f is not None:
        rows.append(("第一阶段 $F$（本文标准误口径）", _iv_num(first_stage_f, 1), "--", "--", "与 CD 同向，供对照"))
    rows.append((
        "Anderson 规范相关性 LM（不可识别）",
        _iv_num(lm, 1),
        f"\\num{{{lm_df}}}",
        _iv_p(lm_p),
        ident,
    ))
    rows.append((
        "Cragg--Donald Wald $F$（弱工具）",
        _iv_num(cd, 1),
        f"\\num{{{diag.get('cd_df1') or k}}}, \\num{{{cd_df2 or '--'}}}" if cd_df2 else "--",
        _iv_p(cd_p),
        weak,
    ))
    if sargan is not None:
        rows.append((
            "Sargan 过度识别检验",
            _iv_num(sargan, 2),
            f"\\num{{{sargan_df}}}",
            _iv_p(sargan_p),
            "不拒绝工具外生" if (sargan_p or 0) >= 0.10 else "拒绝：部分工具可能不外生",
        ))

    body = ["        " + " & ".join([r[0], r[1], r[2], r[3], r[4]]) + r" \\" for r in rows]
    head = ["统计量", "取值", "自由度", "$p$ 值", "判断"]
    tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \footnotesize",
            r"    \setlength{\tabcolsep}{6pt}",
            f"    \\caption{{{tex_text(caption)}}}",
            f"    \\label{{{label or ('tab:' + table_id)}}}",
            r"    \begin{adjustbox}{max width=\textwidth,center}",
            r"    \begin{threeparttable}",
            r"    \begin{tabular}{lcccl}",
            r"        \toprule",
            "        " + " & ".join(head) + r" \\",
            r"        \midrule",
            "\n".join(body),
            r"        \midrule",
            f"        \\multicolumn{{5}}{{l}}{{工具变量个数：\\num{{{k}}}；样本量：{_iv_num(n, 0)}}} \\\\",
            r"        \bottomrule",
            r"    \end{tabular}",
            r"        \begin{tablenotes}[flushleft]\footnotesize",
            r"        \item 注：" + tex_text(note),
            r"        \end{tablenotes}",
            r"    \end{threeparttable}",
            r"    \end{adjustbox}",
            r"\end{table}",
        ]
    )
    layout = {
        "table_id": table_id,
        "caption": caption,
        "kind": "rows",
        "columns": [{"col_id": str(i), "label": h} for i, h in enumerate(head)],
        "terms": [],
        "head": [_plain(h) for h in head],
        "rows": [
            [_plain(r[0]), _plain(r[1]), _plain(r[2]), _plain(r[3]), _plain(r[4])] for r in rows
        ],
    }
    return TableRender(
        tex=tex,
        values={table_id: {**diag, "instrument": instrument, "endogenous": endogenous}},
        claim_ids=[],
        layout=layout,
    )


def _plain(cell: str) -> str:
    """把 LaTeX 片段还原成给网页看的纯文本（只处理本表用到的那几种）。"""
    import re

    out = str(cell)
    out = out.replace("Cragg--Donald", "Cragg–Donald")
    out = re.sub(r"\\num\{([^{}]*)\}", r"\1", out)
    out = out.replace("$<0.001$", "<0.001").replace("$", "")
    return out.replace("\\%", "%")


def write_sidecar(path, render: TableRender) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(render.values, ensure_ascii=False, indent=2), encoding="utf-8")
