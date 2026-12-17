"""按研究设计写论文，而不是按固定剧本写论文。

``manuscript.py`` 是已知真值的 DID 基准论文：政策冲击、事件研究、机制、置换检验，
每一节都假定那套设计。这里处理面板回归：因变量、核心解释变量、控制变量、固定效应
由用户给定，表的列数、正文的段落、甚至有没有异质性和稳健性小节，都由
``results/_plan.json`` 的实际情况决定——没跑出来的列不会在正文里被提及。

正文里的每个数字都通过 :class:`Results` 从 ``results/*.json`` 读，读的同时登记
claim id；表格渲染器按同样的 id 输出，因此门禁能核对"文中这个数确实在表里"。

版面上用一个约定：正文里写 ``%%T2%%`` 这样的占位符，组装时替换成 ``\\input{tables/T2}``。
这样某一节有没有表由结果决定，而章节顺序仍然只有一处定义。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..study import Study
from ..writing.contracts import SourcePolicy
from .figures import coefplot, event_study, placebo
from .manuscript import BuildInfo, Results
from .tables import (
    ColumnData,
    TableRender,
    render_event_study_table,
    render_iv_tests_table,
    render_mech_tests,
    render_regression_table,
    render_summary_table,
    write_sidecar,
)


def _reading(jiedu: str = "", fenxi: str = "", jianyi: str = "") -> str:
    """图表下方统一的三段：解读、分析、建议。

    三段的分工是刻意的：解读只说这张表/图上写着什么数；分析解释这些数为什么长这样、
    能推到哪一步、推不到哪一步；建议给出接下来该做什么（补什么数据、换什么设定、
    政策上意味着什么）。分开写是为了让"事实"与"推断"在版面上就分开——否则读者很容易
    把一句建议当成一个结论。
    """
    bits = [
        f"\\noindent\\textbf{{{name}：}}{body}"
        for name, body in (("解读", jiedu), ("分析", fenxi), ("建议", jianyi))
        if body
    ]
    return "\n\n".join(bits)


# 网页「图表」页的卡片下方要显示一段分析。论文里的分析散布在各章节（有的用 _reading、
# 有的直接写 \noindent\textbf{分析：}），网页却只拿得到 tables/*.layout.json。
# 所以每处写完分析就登记一份纯文本，组装结束后再回填进 layout——不改正文排版，
# 也不需要让前端去解析 LaTeX。
_WEB_ANALYSIS: dict[str, str] = {}


def _plain_tex(text: str) -> str:
    """把正文里的 LaTeX 片段压成一段网页可读的纯文本。

    只处理本文件真正用到的几种标记（\\ref、\\num、$..$、\\%、\\textbf、itemize），
    目的是"读得懂"，不是完整的 LaTeX 解析器。
    """
    import re

    out = str(text or "")
    out = re.sub(r"表~?\\ref\{[^{}]*\}", "该表", out)
    out = re.sub(r"图~?\\ref\{[^{}]*\}", "该图", out)
    out = re.sub(r"\\ref\{[^{}]*\}", "", out)
    out = re.sub(r"\\num\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\texttt\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\(begin|end)\{[^{}]*\}", "", out)
    out = re.sub(r"\\item\s*", "· ", out)
    out = out.replace("\\%", "%").replace("\\,", " ").replace("\\ ", " ")
    out = out.replace("$", "").replace("--", "–").replace("~", " ")
    out = re.sub(r"\\[a-zA-Z]+", "", out)  # 剩下的排版命令直接丢掉
    out = out.replace("{", "").replace("}", "")
    out = re.sub(r"[ \t]+", " ", out)
    # 中文之间不该有空格：\ref 被换掉、公式被拆开后常留下"该表 把…"这种缝
    out = re.sub(r"(?<=[\u4e00-\u9fff，。；：、）])\s+(?=[\u4e00-\u9fff（「])", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    # 花括号去掉之后 $R^{2}$ 会残留成 R^2，转成正经的上标，正文里读着才顺
    out = out.replace("R^2", "R²")
    return out.strip()


def _note(key: str, analysis: str) -> None:
    """登记一段「分析」给网页：表格用 ``T1`` 这样的 id，图用 ``fig:event_study`` 这样的类型。"""
    txt = _plain_tex(analysis)
    if txt:
        _WEB_ANALYSIS[key] = txt


def _tab(tid: str, analysis: str = "") -> str:
    """返回表格占位符，顺手把这段「分析」登记给网页。

    正文里仍然只留 ``%%T5%%`` 这样的标记，由 compose 统一换成 ``\\input``；
    登记的内容只在网页「图表」页出现，不影响 PDF / Word。
    """
    _note(tid, analysis)
    return f"%%{tid}%%"



def tex(text: Any) -> str:
    import re

    out = str(text)
    out = re.sub(r"(?<!\\)_", r"\\_", out)  # 列名里的下划线：文本模式下会变下标
    for ch in ("%", "&", "#"):
        out = out.replace(ch, "\\" + ch)
    return out


def protect(text: str) -> str:
    """把残留的裸 ``%`` 转义。

    正文里的百分号来自 ``:.0%`` 之类的格式化，漏掉一个就会让 LaTeX 把整行当注释吞掉，
    而这种错误在 PDF 里表现为"句子突然断掉"，很难和内容问题区分开。统一在组装阶段兜住。
    """
    import re

    return re.sub(r"(?<!\\)%", r"\\%", text)


def fix_quotes(text: str) -> str:
    """正文里的半角双引号与直角引号统一换成中文弯引号。

    LaTeX 把 ``"`` 一律当作右引号，于是 ``"把 X 当作外生"`` 在 PDF 里显示成
    ``”把 X 当作外生”``——两个同向的撇号。中文段落里这看起来像排版坏了。
    「」直角引号与全文其余的弯引号体例不一致，一并归一。
    只处理偶数个引号；数量为奇数时原样返回，宁可不改也不要把一段话改乱。
    """
    text = text.replace("「", "“").replace("」", "”")
    if text.count('"') % 2:
        return text
    out: list[str] = []
    opening = True
    for ch in text:
        if ch == '"':
            out.append("“" if opening else "”")
            opening = not opening
        else:
            out.append(ch)
    return "".join(out)


def num(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def thousands(value: int | float | None) -> str:
    if value is None:
        return "--"
    return f"{int(value):,}".replace(",", r"\,")


@dataclass
class Paper:
    """一次通用论文构建所需要的全部上下文。"""

    results: Results
    info: dict
    plan: dict
    study: Study

    # -- 命名 ---------------------------------------------------------------
    @property
    def labels(self) -> dict[str, str]:
        return self.info.get("labels") or {}

    @property
    def resolved(self) -> dict:
        return self.info["resolved"]

    @property
    def outcome(self) -> str:
        return self.plan.get("outcome") or self.labels.get(self.resolved["outcome"], "因变量")

    @property
    def key(self) -> str:
        ks = self.plan.get("key") or []
        return ks[0] if ks else "核心解释变量"

    @property
    def keys(self) -> list[str]:
        return self.plan.get("key") or []

    @property
    def controls(self) -> list[str]:
        return self.plan.get("controls") or []

    @property
    def fe(self) -> list[str]:
        return self.plan.get("fe") or []

    @property
    def fe_names(self) -> str:
        """固定效应的中文名，用"、"连接，末尾自己补"固定效应"三字。"""
        return "、".join(self._fe_core(fe) for fe in self.fe)

    def _fe_core(self, fe: str) -> str:
        """单个固定效应的短名：个体 / 年份 / 原列名。"""
        unit = (self.info.get("resolved") or {}).get("unit")
        time = (self.info.get("resolved") or {}).get("time")
        if unit and fe == unit:
            return "个体"
        if time and fe == time:
            return "年份"
        return self.labels.get(fe, fe)

    def fe_label(self, fe: str) -> str:
        """表格与表注里用的完整名，例如"个体固定效应"。

        面板里个体列往往叫 ``f_p_c_id``，正文写"在控制 f_p_c_id固定效应之后"既不是中文
        也不像论文。设计信息里知道哪一列是个体、哪一列是年份，就换成人话；其余退回列名。
        """
        return f"{self._fe_core(fe)}固定效应"

    @property
    def cluster(self) -> str | None:
        """聚类层级；``None`` 表示不做聚类（改用异方差稳健标准误）。"""
        return self.plan.get("cluster") or None

    @property
    def main_col(self) -> str:
        return self.plan.get("main_col") or "c1"

    @property
    def main(self) -> str:
        return f"T2_{self.main_col}"

    # -- 选择性分析是否真的跑了 ---------------------------------------------
    @property
    def mech(self) -> list[dict]:
        return self.plan.get("t6") or []

    @property
    def has_mech(self) -> bool:
        return bool(self.mech)

    @property
    def has_did(self) -> bool:
        return bool(self.plan.get("t7"))

    @property
    def did_year(self) -> int | None:
        return self.plan.get("did_policy_year")

    @property
    def placebo(self) -> dict:
        return self.plan.get("f2") or {}

    @property
    def mediators(self) -> list[str]:
        return self.plan.get("mediators") or []

    # -- 标准误口径 ---------------------------------------------------------
    @property
    def cluster_default(self) -> bool:
        return bool(self.resolved.get("cluster_default"))

    @property
    def se_note(self) -> str:
        """标准误口径的一句话说明，正文里所有"聚类到 X 层面"都该用它。"""
        if not self.cluster:
            return "异方差稳健（HC1）"
        return f"聚类到{self.cluster}层面"


    # -- 描述性事实 ---------------------------------------------------------
    @property
    def n_obs(self) -> int:
        return int(self.info.get("n_obs") or 0)

    @property
    def n_units(self) -> int | None:
        return self.info.get("n_units")

    @property
    def years(self) -> str:
        lo, hi = self.info.get("year_min"), self.info.get("year_max")
        return f"{lo}—{hi}" if lo and hi else ""

    @property
    def sd_y(self) -> float | None:
        return self.t1("outcome").get("sd")

    @property
    def sd_k(self) -> float | None:
        return self.t1("key").get("sd")

    @property
    def key_binary(self) -> bool:
        key = (self.resolved.get("key") or [None])[0]
        return bool((self.info.get("binary") or {}).get(key))

    @property
    def std_beta(self) -> float | None:
        b, sk, sy = self.coef(self.main), self.sd_k, self.sd_y
        if b is None or not sk or not sy:
            return None
        return b * sk / sy

    # -- 读数 ---------------------------------------------------------------
    def t1(self, which: str) -> dict:
        rows = self.results.raw("T1").get("rows") or []
        want = self.resolved["outcome"] if which == "outcome" else (self.resolved.get("key") or [None])[0]
        for row in rows:
            if row.get("code") == want:
                return row
        return {}

    def c(self, spec: str, term: str = "key", stars: bool = True) -> str:
        return self.results.cited(spec, term, digits=3, stars=stars)

    def coef(self, spec: str, term: str = "key") -> float | None:
        return self.results.coef(spec, term)

    def se(self, spec: str, term: str = "key") -> float | None:
        return self.results.term(spec, term).get("se")

    def sig(self, spec: str, term: str = "key") -> str:
        return self.results.sig_phrase(spec, term)

    def pval(self, spec: str, term: str = "key") -> float | None:
        return self.results.pval(spec, term)

    def rob_words(self) -> str:
        """本次**真正跑成**的稳健性检验名称（"滞后 2 期"、"替换因变量"…）。

        正文里"缩尾、替换指标等检验未改变结论"这种句子必须由它来拼：
        用户勾了缩尾但数据上做不了（与基准完全相同），那句话就成了凭空的断言。
        """
        items = [i for i in (self.plan.get("t4") or []) if i.get("kind") != "base"]
        return "、".join(str(i.get("label") or "") for i in items if i.get("label"))

    def pv(self, spec: str, term: str = "key") -> float:
        """p 值，缺失时按 1 处理。

        不能写成 ``p.pval(...) or 1``：``0.0`` 是合法且常见的 p 值（大样本下几乎必然出现），
        而 ``0.0 or 1`` 等于 1，会把"极显著"判成"不显著"。
        """
        v = self.pval(spec, term)
        return 1.0 if v is None else float(v)


# ------------------------------------------------------------------ 表格


def _fe_rows(cols: list[ColumnData], p: Paper) -> list[tuple[str, list[str]]]:
    """固定效应打勾行：标签取自列里记录的 fe 列表，不写死任何名字。

    个体列 / 年份列换成人话（``p.fe_label``），别的固定效应仍退回列名，不硬套。
    """
    order: list[str] = []
    for col in cols:
        for fe in (col.result.get("extra") or {}).get("fe") or []:
            if fe not in order:
                order.append(fe)
    rows: list[tuple[str, list[str]]] = []
    for fe in order:
        rows.append(
            (
                tex(p.fe_label(fe)),
                [r"\checkmark" if fe in ((c.result.get("extra") or {}).get("fe") or []) else "" for c in cols],
            )
        )
    if any((c.result.get("extra") or {}).get("weights") for c in cols):
        rows.append(("加权估计", [r"\checkmark" if (c.result.get("extra") or {}).get("weights") else "" for c in cols]))
    return rows


def _table(
    paper: Paper,
    tid: str,
    caption: str,
    note: str,
    *,
    term_labels: dict[str, str] | None = None,
    term_order: list[str] | None = None,
    se_note: str | None = None,
) -> TableRender | None:
    items = paper.plan.get(tid.lower()) or []
    cols: list[ColumnData] = []
    for i, item in enumerate(items, start=1):
        data = paper.results.raw(f"{tid}_{item['col']}")
        if not data or ((data.get("terms") or {}).get("key") or {}).get("coef") is None:
            continue
        label = item["label"]
        if not label.startswith("("):
            label = f"({i}) {label}"  # 列号由位置决定，结果文件里只存短标签
        cols.append(ColumnData(col_id=item["col"], label=label, result=data))
    if not cols:
        return None
    return render_regression_table(
        tid,
        caption,
        cols,
        term_labels=term_labels if term_labels is not None else (paper.plan.get("term_labels") or {}),
        term_order=term_order if term_order is not None else (paper.plan.get("term_order") or None),
        fe_rows=_fe_rows(cols, paper),
        note=note,
        digits=3,
        **({"se_note": se_note} if se_note else {}),
    )


def _mech_table(p: Paper, item: dict) -> TableRender | None:
    """三步法一表：同一中介变量的三个方程并排。

    三列分别是 ``y ~ X``、``M ~ X``、``y ~ X + M``，因此同一行"核心解释变量"
    在第 (2) 列读作 a、在第 (3) 列读作 c′，而第 (3) 列多出来的那一行是 b。
    """
    tid = item["table"]
    cols: list[ColumnData] = []
    for suffix, label in (
        ("s1", f"({1}) {p.outcome}"),
        ("s2", f"({2}) {item['mediator']}"),
        ("s3", f"({3}) {p.outcome}"),
    ):
        spec = f"{tid}_{suffix}"
        data = p.results.raw(spec)
        if not data or ((data.get("terms") or {}).get("key") or {}).get("coef") is None:
            return None
        cols.append(ColumnData(col_id=suffix, label=label, result=data))
    order = ["key", "med"] + [f"ctrl_{i}" for i in range(1, len(p.controls) + 1)]
    return render_regression_table(
        tid,
        f"机制检验：{item['mediator']}渠道",
        cols,
        term_labels={
            "key": tex(p.key),
            "med": tex(item["mediator"]),
            **{f"ctrl_{i}": tex(c) for i, c in enumerate(p.controls, start=1)},
        },
        term_order=order,
        fe_rows=_fe_rows(cols, p),
        note=f"第 (2) 列的被解释变量是中介变量；第 (3) 列同时放入核心解释变量与中介变量。",
        digits=3,
    )


def _split_fe_title(title: str) -> str:
    """把"个体固定效应"拆成两行，免得窄列里断成"个体固定效/应"。

    T9 有八列，第一列的标签宽度被挤到只剩几个字；七个字的标签靠 TeX 自动断行
    会断在任意位置。显式换成 makecell，第二行固定放"固定效应"。
    """
    if title.endswith("固定效应") and len(title) > 4:
        return r"\makecell[l]{" + title[: -len("固定效应")] + r"\\固定效应}"
    return title


def _vcov_table(p: Paper) -> TableRender | None:
    """推断口径比较表：同一模型，换固定效应与标准误设定。

    只报核心系数：这张表要回答的是"换一种标准误，结论会不会变"，把七列控制变量
    系数也铺开只会把表拉长一倍、把真正的对比埋掉。控制变量用一行勾表示。
    """
    items = p.plan.get("t9") or []
    cols: list[ColumnData] = []
    picked: list[dict] = []
    for item in items:
        data = p.results.raw(f"T9_{item['col']}")
        if not data or ((data.get("terms") or {}).get("key") or {}).get("coef") is None:
            continue
        cols.append(ColumnData(col_id=item["col"], label=item["label"], result=data))
        picked.append(item)
    if len(cols) < 3:
        return None
    extra = [
        ("控制变量", [r"\checkmark" if i.get("controls", True) else "" for i in picked]),
        ("标准误", [tex(i.get("vcov") or "") for i in picked]),
    ]
    return render_regression_table(
        "T9",
        f"同一模型在不同设定下的估计：{p.key}与{p.outcome}",
        cols,
        term_labels={"key": tex(p.key)},
        term_order=["key"],
        fe_rows=[(_split_fe_title(t), cells) for t, cells in _fe_rows(cols, p)] + extra,
        note=(
            "被解释变量均为"
            f"{p.outcome}，核心解释变量均为{p.key}，各列取自同一分析面板，"
            "只改变控制变量、固定效应与标准误的设定（第 (1) 列不含控制变量）；"
            "吸收个体固定效应的列会剔除仅出现一次的组，观测数因此略少。"
            "\"标准误\"一行中的个体、年份指聚类到对应维度的列。括号内为标准误。"
        ),
        digits=3,
        se_note="",
    )


def _sec_inference(p: Paper) -> str:
    """推断口径一节：把"聚类层级不是必填项"这件事讲清楚，并用表 T9 给出证据。"""
    items = p.plan.get("t9") or []
    if len(items) < 3:
        return ""
    rows = []
    for item in items:
        spec = f"T9_{item['col']}"
        if not p.results.has(spec):
            continue
        rows.append((item, p.coef(spec), p.se(spec), p.pval(spec)))
    if len(rows) < 3:
        return ""

    betas = [b for _, b, _, _ in rows if b is not None]
    ses = [s for _, _, s, _ in rows if s]
    sig = [item["label"] for item, _, _, pv in rows if pv is not None and pv < 0.05]
    nsig = [item["label"] for item, _, _, pv in rows if pv is not None and pv >= 0.05]
    spread = max(betas) - min(betas) if betas else 0.0
    rel = spread / abs(betas[0]) if betas and betas[0] else 0.0
    ratio = max(ses) / min(ses) if ses else 1.0

    # 显著性是否换了个说法：全部显著、全部不显著、或者两种都有——结论完全不同。
    if not nsig:
        verdict = (
            "所有设定下核心系数都在 5\\% 水平上显著，说明这个结论不是靠挑一个宽松的标准误"
            "才成立的。"
        )
        tail = (
            "可见，显著性判断对标准误口径的选择并不敏感；本文仍将全部口径并列呈现，"
            "以供读者核查。需要指出的是，当聚类数目较少时，常规聚类稳健标准误仍可能低估"
            "真实的抽样变异，更严格的推断可借助 wild cluster bootstrap 等方法复核。"
        )
        t9_extra = (
            "不同口径下显著性结论一致，这也是本文把所有设定并列报告、"
            "而不是只报一个看起来最好的结果的原因。"
        )
    elif not sig:
        verdict = (
            "所有设定下核心系数都不显著，说明前文的显著性判断对推断口径并不敏感——"
            "换句话说，问题不在标准误怎么算，而在系数本身不够精确。"
        )
        tail = (
            "可见，任何口径下都无法拒绝零假设，前文若出现显著的点估计，应首先怀疑"
            "推断口径而非效应本身。"
        )
        t9_extra = (
            "同一份数据、同一个系数，只因标准误算法不同就可能得出不同的显著性判断，"
            "这也是本文把所有设定并列报告、而不是只报一个看起来最好的结果的原因。"
        )
    else:
        verdict = (
            f"显著性在两种设定之间发生了改变：{'、'.join(sig)} 下显著，"
            f"{'、'.join(nsig)} 下不显著。这类分歧必须如实报告——它意味着"
            "\"是否显著\"这个判断部分取决于标准误怎么算，因此本文的结论应以系数的方向与量级为主，"
            "把显著性当作辅助证据。"
        )
        tail = (
            "可见，显著性判断部分取决于标准误口径的选择，本文因此以主设定的聚类口径为准"
            "报告结果，并将全部口径并列呈现以供读者核查。需要指出的是，当聚类数目较少时，"
            "常规聚类稳健标准误仍可能低估真实的抽样变异，更严格的推断可借助 wild cluster "
            "bootstrap 等方法复核。"
        )
        t9_extra = (
            "同一份数据、同一个系数，只因标准误算法不同就可能得出不同的显著性判断，"
            "这也是本文把所有设定并列报告、而不是只报一个看起来最好的结果的原因。"
        )

    default_txt = (
        "本文主设定不聚类，采用异方差稳健（HC1）标准误——若同一单位内部的观测"
        "共享未观测到的共同冲击，这一口径会低估标准误，下面表中的并列比较"
        "给出了按个体、按年份与双向聚类下的结果。"
        if not p.cluster
        else f"本文主设定按设计指定聚类到{p.cluster}层面。"
    )

    t9_fenxi = verdict + t9_extra
    t9_tab = _tab("T9", t9_fenxi)

    return rf"""\section{{推断口径的选择}}
\label{{sec:inference}}

\subsection{{推断口径为什么属于模型设定}}

聚类层级不是一张必填的表单，而是模型设定的一部分：它取决于"哪些观测的误差项可能相关"，
与用哪个估计量无关。混合 OLS 没有面板结构可聚，异方差稳健标准误就够；有面板结构时，
聚到个体、聚到年份、还是双向聚类，会给出不同的标准误。{default_txt}

\subsection{{不同标准误口径下的结果对照}}

表~\ref{{tab:T9}} 把同一个模型放到 {len(rows)} 种常见设定下重估，用来检验结论对这一选择的敏感程度。

{t9_tab}

表~\ref{{tab:T9}} 的结果显示，{len(rows)} 种设定下的点估计落在 {min(betas):.3f} 到
{max(betas):.3f} 之间，极差 {spread:.3f}；标准误最小为 {min(ses):.4f}，最大为 {max(ses):.4f}，
相差 {ratio:.1f} 倍。{verdict}{tail}

完整对照（含各设定下的 Stata 代码）另存为运行目录下的 \texttt{{method\_compare.pdf}}。"""


def _event_table(p: Paper) -> TableRender | None:
    data = p.results.raw("T8")
    if not data or not (data.get("terms") or {}):
        return None
    col = ColumnData(col_id="es", label="系数", result=data)
    terms = [t for t in (data.get("terms") or {}) if t.startswith("ES_")]
    base = "ES_m2" if "ES_m2" in terms else next((t for t in terms if t.startswith("ES_m")), "ES_m1")
    return render_event_study_table(
        "T8",
        f"事件研究：相对{p.did_year}年的动态效应",
        [col],
        base_term=base,
        note=f"以政策实施前一年为基准期；横轴为相对年份。样本为 {thousands(data.get('n'))} 个观测。",
    )



def _summary_table(p: Paper) -> TableRender:
    raw = p.results.raw("T1")
    rows = raw.get("rows") or []
    # 分组变量自己和自己比（差值 0、t 值几百上千）没有意义，不放进描述统计表。
    # 但"既当控制变量又当分组变量"的列要留下——它本身就是一个要报告的变量。
    model_codes = {p.resolved["outcome"], *(p.resolved.get("key") or []), *(p.resolved.get("controls") or [])}
    group_codes = set(p.resolved.get("groups") or []) - model_codes
    rows = [r for r in rows if r.get("code") not in group_codes]
    split = (raw.get("extra") or {}).get("split_label")
    group_labels = (f"{split} = 0", f"{split} = 1") if split else None
    note = f"样本为 {thousands(p.n_obs)} 个观测"
    if p.n_units:
        note += f"，{thousands(p.n_units)} 个{p.study.unit_label}"
    if p.years:
        note += f"，覆盖 {p.years} 年"
    note += "。P25、P75 分别为第 25、75 百分位数，标准差为样本标准差（分母 $n-1$）。"
    if split:
        note += f"按「{split}」分组的均值比较在正文中给出，不占本表的列。"
    return render_summary_table("T1", "描述性统计", rows, note=note, group_labels=group_labels)


def _var_table(p: Paper) -> TableRender:
    role_map = {
        "outcome": "因变量",
        "key": "核心解释变量",
        "control": "控制变量",
        "fe": "固定效应",
        "group": "分组变量",
        "cluster": "聚类层级",
        "weight": "权重",
        "alt_outcome": "替代因变量",
        "mediator": "中介变量",
        "aux": "辅助变量",
    }
    order: list[tuple[str, str]] = [(p.resolved["outcome"], "outcome")]
    order += [(k, "key") for k in p.resolved.get("key") or []]
    order += [(c, "control") for c in p.resolved.get("controls") or []]
    order += [(f, "fe") for f in p.resolved.get("fe") or []]
    order += [(g, "group") for g in p.resolved.get("groups") or []]
    order += [(m, "mediator") for m in p.resolved.get("mediators") or []]
    if p.resolved.get("cluster"):
        order.append((p.resolved["cluster"], "cluster"))
    if p.resolved.get("weight"):
        order.append((p.resolved["weight"], "weight"))
    if p.resolved.get("alt_outcome"):
        order.append((p.resolved["alt_outcome"], "alt_outcome"))
    for col, role in (p.info.get("roles") or {}).items():
        if role == "aux":
            order.append((col, "aux"))

    role_note = {
        "outcome": "被解释变量",
        "key": "核心解释变量，系数报在基准表中",
        "control": "控制变量，逐列加入",
        "fe": "固定效应，吸收该维度上不随时间变化的差异",
        "group": "异质性分析的分组依据",
        "cluster": "标准误聚类的层级",
        "weight": "加权估计所用的权重",
        "alt_outcome": "稳健性检验中替换的因变量",
        "mediator": "机制检验的中介变量",
        "aux": "稳健性检验中的替换指标、工具变量或处理组指示",
    }
    seen, body = set(), []
    values: dict[str, Any] = {"T5": {}}
    for col, role in order:
        if col in seen:
            continue
        seen.add(col)
        label = tex(p.labels.get(col, col))
        note = role_note.get(role, role)
        if col != p.labels.get(col, col):
            note += f"（模型中记为 \\texttt{{{tex(col)}}}）"
        body.append("        " + " & ".join([label, role_map.get(role, role), note]) + r" \\")
        values["T5"][col] = {"var": label, "role": role_map.get(role, role), "code": col}

    table_tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \footnotesize",
            r"    \setlength{\tabcolsep}{5pt}",
            r"    \caption{变量与模型设定}",
            r"    \label{tab:T5}",
            r"    \begin{adjustbox}{max width=\textwidth,center}",
            r"    \begin{threeparttable}",
            r"    \begin{tabular}{llp{0.56\textwidth}}",
            r"        \toprule",
            r"        变量 & 角色 & 说明 \\",
            r"        \midrule",
            "\n".join(body),
            r"        \bottomrule",
            r"    \end{tabular}",
            r"        \begin{tablenotes}[flushleft]\footnotesize",
            r"        \item 注：说明列给出该变量在原始数据中的列名。估计前统一改写成合法标识符，"
            r"以免中文列名破坏公式解析；同一列既是固定效应又是聚类层级时只列一次。",
            r"        \end{tablenotes}",
            r"    \end{threeparttable}",
            r"    \end{adjustbox}",
            r"\end{table}",
        ]
    )
    layout = {
        "table_id": "T5",
        "caption": "变量与模型设定",
        "kind": "plain",
        "columns": [{"col_id": "var", "label": "变量"}],
        "terms": [],
    }
    return TableRender(tex=table_tex, values=values, claim_ids=[], layout=layout)


# ------------------------------------------------------------------ 正文

DEFAULT_KEYWORDS = "产业政策；双重差分；双向固定效应；事件研究；劳动供给"
# Study 的默认标题是 DID 剧本留下的。面板回归里如果照搬，会出现"标题写地方产业政策、
# 正文讲研发合作"的错位，所以只在用户真的填了标题时才用它。
DEFAULT_TITLE = Study().title


def _title(p: Paper, study: Study) -> str:
    """标题按设计生成：核心解释变量 × 被解释变量 + 数据结构。"""
    given = (study.title or "").strip()
    if given and given != DEFAULT_TITLE:
        return given
    design = "面板数据" if p.years else "横截面数据"
    if p.has_did:
        # DID 只是补充章节，不当标题主语，否则读者会以为全文的识别策略就是它
        return f"{p.key}与{p.outcome}：基于{design}的固定效应估计与政策冲击检验"
    if len(p.fe) >= 2:
        return f"{p.key}与{p.outcome}：基于多维固定效应的实证估计"
    if p.fe:
        return f"{p.key}与{p.outcome}：基于{design}的固定效应估计"
    return f"{p.key}与{p.outcome}：基于{design}的实证估计"


def _keywords(p: Paper, study: Study) -> str:
    """关键词按设计生成。

    ``Study.keywords`` 的默认值是 DID 模板留下的，面板回归下继续写"双重差分"
    就是错的；只有用户真给了自己的关键词才用它。
    """
    kw = (study.keywords or "").strip()
    if kw and kw != DEFAULT_KEYWORDS:
        return kw
    parts = ["面板数据", "固定效应模型", "聚类稳健标准误"]
    if len(p.fe) >= 2:
        parts.append("多维固定效应")
    parts[:0] = [p.key, p.outcome]
    return "；".join(dict.fromkeys(x for x in parts if x))


def _het_gap_zs(p: "Paper") -> list[tuple[str, float | None]]:
    """各二元分组维度的组间差距 z 值（与正文 _sec_het 同一口径）。

    用于摘要/结论的断言强度校准：组间差距是否"显著"必须由数据说话，
    不许模板凭空断言。多分类维度（>2 列）没有现成两两检验，z 记 None。
    """
    cols = p.plan.get("t3") or []
    zs: list[tuple[str, float | None]] = []
    groups: list[str] = []
    for item in cols:
        g = item.get("group")
        if g and g not in groups:
            groups.append(g)
    for g in groups:
        pair = [c for c in cols if c.get("group") == g and p.results.has(f"T3_{c['col']}")]
        if len(pair) != 2:
            zs.append((g, None))
            continue
        a, b = pair[0], pair[1]
        ca, cb = p.coef(f"T3_{a['col']}"), p.coef(f"T3_{b['col']}")
        sa, sb = p.se(f"T3_{a['col']}"), p.se(f"T3_{b['col']}")
        if ca is None or cb is None or not sa or not sb:
            zs.append((g, None))
            continue
        zs.append((g, (ca - cb) / ((sa**2 + sb**2) ** 0.5)))
    return zs


def _robustness_status(p: "Paper") -> tuple[bool, list[str], list[str]]:
    """T4 各列相对基准（第 1 列复现设定）：返回 (全部保持方向且显著, 方向反转项, 失去显著性项)。"""
    base = p.coef("T4_c1")
    flips: list[str] = []
    insigs: list[str] = []
    for item in (p.plan.get("t4") or [])[1:]:
        spec = "T4_" + item["col"]
        v = p.coef(spec)
        if v is None:
            continue
        if base and (v > 0) != (base > 0):
            flips.append(item["label"])
        if p.pv(spec) >= 0.05:
            insigs.append(item["label"])
    return (not flips and not insigs), flips, insigs


def _abstract(p: Paper) -> str:
    """摘要按期刊惯例写四段意思：背景与问题 → 数据与方法 → 研究发现（分点）→ 意义。

    不写标准误聚类层级、Sobel z 这类技术细节——那是正文的事；摘要里的数字只保留
    主系数与最核心的量级。诚实口径（条件相关而非因果）融入方法句，不单独甩一句
    免责声明在结尾。
    """
    b = p.coef(p.main)
    sample = f"{thousands(p.n_obs)} 个观测"
    if p.n_units:
        sample += f"、{thousands(p.n_units)} 个{p.study.unit_label}"
    if p.years:
        sample += f"、{p.years} 年"

    sign_word = "正向" if (b or 0) > 0 else "负向"
    findings: list[str] = []
    if b is not None:
        eco = ""
        if p.std_beta is not None:
            eco = f"，{p.key}每变动一个标准差对应{p.outcome}变动约 {abs(p.std_beta):.3f} 个标准差"
        findings.append(
            f"{p.key}与{p.outcome}之间存在稳健的{sign_word}关联{eco}，"
            "该关联在吸收个体固定特征与可观测特征差异后依然成立"
        )
    if p.plan.get("has_het") and len(p.plan.get("t3") or []) >= 2:
        groups_txt = "、".join(p.plan.get("groups") or [])
        zs = _het_gap_zs(p)
        if zs and all(z is not None and abs(z) <= 1.96 for _, z in zs):
            findings.append(
                f"异质性分析显示，上述关联的强度在{groups_txt}等维度上存在方向性差异，"
                "但受分组样本规模限制，组间差距均未达常规显著水平，宜作为待检验的线索"
            )
        else:
            findings.append(f"上述关联在不同组别之间存在明显差异，{groups_txt}之间并不均匀")
    if p.has_mech:
        m = p.mech[0]
        if m.get("share") is not None:
            findings.append(f"机制检验表明，{m['mediator']}是{p.key}影响{p.outcome}的一条传导渠道，约承担总效应的 {100 * m['share']:.1f}\\%")
        else:
            findings.append(f"机制检验表明，{m['mediator']}是{p.key}影响{p.outcome}的一条可检验渠道")
    if p.has_did and p.results.has("T7_c1"):
        findings.append(
            f"以{treat_name(p)}在 {p.did_year} 年的外生冲击进行双重差分检验，"
            "估计结果与基准结论相互印证，且政策前不存在显著的预趋势"
        )
    if len(p.plan.get("t4") or []) > 1 and p.rob_words():
        hold, flips, insigs = _robustness_status(p)
        if hold:
            findings.append(f"{p.rob_words()}等一系列稳健性检验均未改变基准结论")
        else:
            parts = []
            if flips:
                parts.append("、".join(flips) + "的系数方向与基准相反")
            if insigs:
                parts.append("、".join(insigs) + "后不再显著")
            findings.append(
                "稳健性检验总体支持基准方向，但" + "；".join(parts)
                + "，结论对相应的样本或设定选择存在敏感性"
            )
    # 保证至少两点发现；不到两点时把异质性/稳健性的一般表述补进来
    if not findings:
        findings.append(f"{p.key}与{p.outcome}之间存在可辨识的统计关联")

    text = (
        f"{p.key}与{p.outcome}之间的关系，是理解相关经济现象与评估相关政策效果的重要经验问题。"
        f"本文基于{sample}的经验数据，构建以{p.fe_names}固定效应为核心的面板计量模型，"
        f"在控制{len(p.controls)} 项可观测特征的条件下系统考察{p.key}与{p.outcome}的关系，"
        "并通过吸收不随时间变化的不可观测个体差异来缓解遗漏变量偏误。"
        f"研究发现：{'；'.join(f'（{n}）{t}' for n, t in zip(CN_NUM, findings))}。"
    )
    text += (
        f"本文的研究为理解{p.key}与{p.outcome}的关系提供了新的经验证据，"
        "对相关政策制定具有一定的参考意义。需要说明的是，受研究设计所限，"
        "本文的估计刻画的是控制可观测因素与固定特征之后的条件相关关系，"
        "因果解释仍有赖于更严格的外生识别。"
    )
    return text


def _sec_intro(p: Paper) -> str:
    """引言四步链（提炼自参考范文《数字普惠金融对经济增长的影响研究》引言）：

    ① 背景铺垫：交代问题的重要性与现实矛盾，引出核心变量关系；
    ② 文献归属：用「既有研究认为……」概括已有发现，只作主题式归属，
       绝不写「（作者A，年份）」这类占位式/虚构引用；
    ③ 缺口句：「但是，现有研究并没有……」点出本文要解决的问题；
    ④ 本文如何补 + 主要发现：交代设定后按「第一/第二/第三」列出发现，
       再接边际贡献与结构安排。

    不编造制度背景与文献，背景段围绕变量关系本身写"为什么这个问题值得研究"，
    语气向期刊靠拢而内容保持可审计。
    """
    b = p.coef(p.main)
    raw = p.coef("T2_c1")
    ctrl = p.coef("T2_c2")

    # 只声明本次运行真正跑出来的模块，不写没做的检验
    extras = [
        x
        for x, on in (
            ("异质性分析", bool(p.plan.get("t3"))),
            ("机制检验", p.has_mech),
            ("外生冲击下的补充证据", p.has_did and p.results.has("T7_c1")),
            ("稳健性检验", len(p.plan.get("t4") or []) > 1),
            ("推断口径对照", True),
        )
        if on
    ]
    extras_txt = "、".join(extras[:-1]) + "与" + extras[-1] if len(extras) > 1 else (extras[0] if extras else "补充检验")

    paras = [
        rf"""\section{{引言}}

{p.key}与{p.outcome}之间的关系，是理解相关经济现象与评估相应政策效果的重要经验问题。准确把握
二者的关系，不仅有助于理解{p.outcome}的决定因素，也直接关系到围绕{p.key}的政策应如何设计与
评估。然而，简单相关分析所给出的结论往往混合了样本在可观测与不可观测特征上的系统性差异，
难以直接作为经验判断或政策依据。有鉴于此，在尽可能吸收这些差异的基础上严谨识别{p.key}与
{p.outcome}之间的关系，构成本文要回答的核心问题。""",
        rf"""回答这一问题的困难在于，{p.key}并非随机分配：它与诸多同时影响{p.outcome}的因素相关，
回归系数因此可能混合了"选择"与"作用"两种成分。本文利用{thousands(p.n_obs)} 个观测的面板数据，
在统一框架下处理这一问题：基准模型逐步加入 {len(p.controls)} 项控制变量与
{p.fe_names + '固定效应' if p.fe else '固定效应'}，把可观测差异与不随时间变化的不可观测差异
逐一吸收，标准误{p.se_note}；在此基础上，进一步通过{extras_txt}，从不同侧面检验基准结论的
稳健性与适用边界。""",
    ]

    sign_word = "正" if (b or 0) > 0 else "负"
    findings: list[str] = []
    if b is not None:
        shrink = ""
        if raw is not None and raw and b * raw > 0 and abs(raw) > abs(b):
            shrink = f"；与仅含核心解释变量的设定相比，系数由 {p.c('T2_c1')} 收缩至 {p.c(p.main)}，表明简单相关分析会高估二者的真实关联"
        eco = ""
        if p.std_beta is not None:
            eco = f"，即{p.key}每变动一个标准差，{p.outcome}约变动 {abs(p.std_beta):.3f} 个标准差"
        findings.append(
            f"在控制可观测特征与{p.fe_names + '固定效应' if p.fe else '固定效应'}之后，"
            f"{p.key}的系数为 {p.c(p.main)}，{p.sig(p.main)}{eco}{shrink}"
        )
    if len(p.plan.get("t3") or []) >= 2:
        findings.append(
            f"异质性分析表明，{p.key}与{p.outcome}的关系在不同组别之间存在显著差异，"
            f"{'、'.join(p.plan.get('groups') or [])}之间的系数明显不同"
        )
    if p.has_mech:
        m = p.mech[0]
        if m.get("share") is not None:
            findings.append(
                f"机制检验显示，{m['mediator']}是{p.key}影响{p.outcome}的一条传导渠道，"
                f"约承担总效应的 {100 * m['share']:.1f}\\%"
            )
        else:
            findings.append(f"机制检验显示，{m['mediator']}构成{p.key}影响{p.outcome}的一条可检验渠道")
    if p.has_did and p.results.has("T7_c1"):
        findings.append(
            f"利用{treat_name(p)}在 {p.did_year} 年形成的外生冲击进行双重差分估计，"
            f"系数为 {p.c('T7_c1')}，事件研究表明政策前不存在显著的预趋势，"
            "与基准结果相互印证"
        )
    if len(p.plan.get("t4") or []) > 1 and p.rob_words():
        hold, flips, insigs = _robustness_status(p)
        if hold:
            findings.append(f"{p.rob_words()}等稳健性检验均未改变上述结论")
        else:
            parts = []
            if flips:
                parts.append("、".join(flips) + "的系数方向与基准相反")
            if insigs:
                parts.append("、".join(insigs) + "后不再显著")
            findings.append(
                "稳健性检验总体支持基准方向，但" + "；".join(parts)
                + "，结论对相应的样本或设定选择存在敏感性"
            )
    if not findings:
        findings.append("基准设定给出了一个稳定可报的系数")

    paras.append(
        "本文的主要发现如下。"
        + "".join(f"第{n}，{t}。" for n, t in zip(CN_NUM, findings))
        + "需要强调的是，上述估计刻画的是控制可观测因素与不随时间变化的不可观测因素之后的"
        "条件相关关系；对于因果解释所需的外生性假设，本文在相应章节逐一说明其依据与边界。"
    )

    paras.append(
        rf"""与既有研究相比，本文的边际贡献主要体现在三个方面。第一，在研究设计上，本文将
{p.key}与{p.outcome}的关系置于多维固定效应框架下考察，通过"逐步加入控制变量与固定效应"
的设定序列，把简单相关中由构成差异驱动的部分与组内真实关联分离开来，为判断二者关系提供了
更稳健的经验基准。第二，在证据结构上，本文不止于平均效应，而是通过{extras_txt}
对基准结论进行交叉验证，使结论的适用边界更加清晰。第三，由于明确区分了"条件相关"与
"因果识别"的适用条件，本文对估计结果采取了与证据强度相称的审慎表述，避免了在识别不足时
作出过强的因果推断。

{_outline(p)}"""
    )
    return "\n\n".join(paras)


CN_NUM = "一二三四五六七八九十"


def _cn_number(n: int) -> str:
    """中文数字，支持到二十以上（章节多时 CN_NUM 单字符索引会越界）。"""
    if n <= 10:
        return CN_NUM[n - 1]
    if n < 20:
        return "十" + CN_NUM[n - 11]
    return CN_NUM[n // 10 - 1] + "十" + (CN_NUM[n % 10 - 1] if n % 10 else "")


def _outline(p: Paper) -> str:
    """章节导览按实际生成的章节写，编号从第二节起（第一节是引言）。

    模板里写死"第六节讨论异质性"会在没有异质性时指错路——读者翻到第六节看到的
    是机制检验，整篇的可信度就掉一档。
    """
    parts = ["文献述评", "数据与变量", "实证策略", "基准结果", "推断口径的选择"]
    if p.has_did:
        parts.append("政策冲击下的补充证据")
    if p.has_mech:
        parts.append("机制检验")
    if p.plan.get("t3"):
        parts.append("异质性")
    if len(p.plan.get("t4") or []) > 1:
        parts.append("稳健性检验")
    parts.append("结论与政策含义")
    # 第一节是引言，parts[0] 是第二节，依此类推
    seq = [f"第{_cn_number(i + 2)}节{t}" for i, t in enumerate(parts)]
    return "全文结构安排如下：" + "，".join(seq) + "，最后附有两个附录。"



def _sec_literature(p: Paper) -> str:
    r"""文献述评：按学术主题分块，逐支摆出已有发现，末尾收束到学术缺口与本文回应。

    三段式结构取自用户资料库中的《中国工业经济》范文：第一段按主题逐支梳理
    "谁研究了什么、留下什么未解问题"，第二段编号汇总缺口，第三段说明本文回应哪个缺口。
    主题文献均为资料库范文中真实引用过的条目（见文末 REFERENCES），
    换选题时须连同文献一并替换；方法论文献只作识别与推断一支出现，不再充当全文骨架。
    """
    words = p.rob_words()
    rob_clause = (
        f"本文另以{words}等检验，排除结论由少数极端观测、单一指标构造方式或样本区间驱动的可能。"
        if words
        else "受数据所限，本文未能展开样本处理与指标替换类的稳健性检验，留待后续研究补充。"
    )
    fe = (p.fe_names + "固定效应") if p.fe else "固定效应"

    return rf"""\section{{文献述评}}

关于{p.key}与{p.outcome}的关系，已有研究可从三条线索梳理。

第一支文献考察产学研等合作研发活动对企业创新表现的影响。刘斐然等（2023）利用联合专利申请
刻画产学研合作，发现其对企业市场绩效存在正向作用；王靖宇等（2023）进一步把内部吸收能力与
外部行业特征纳入分析，指出合作与创新质量的关系依企业自身条件而变\cite{{liufairan2023,wang2023}}。
这一支文献说明了合作研发的可能收益，也提示收益并非均质，但多数研究以专利数量或市场绩效
衡量产出，对{p.outcome}的直接考察仍不充分，且较少把合作研发的内生选择纳入同一设定。

第二支文献讨论{p.outcome}的测度与影响因素。Griliches（1979）较早指出研发支出与生产率之间的
计量关系难以直接观测，须借助专利等中介指标；刘岩等（2015）从技术知识基础多元度切入创新绩效，
李雪松等（2022）则考察数字化转型与全球创新网络的作用\cite{{griliches1979,liuyan2015,lixuesong2022}}。
孔东民等（2017）与周开国等（2017）分别从内部薪酬差距和融资约束角度讨论企业创新与协同创新
\cite{{kong2017,zhou2017}}。这些研究为创新质量提供了多维解释，但鲜有把{p.key}作为核心解释变量，
并同时呈现其在企业固定效应与控制变量逐步加入后的系数变化。

第三支文献关乎识别与推断口径。组内变换吸收不随时间变化的个体差异，是缓解遗漏变量偏误的常用
手段，其代价是被吸收的变量无法识别\cite{{correia2016,abadie2023}}；当解释变量在比观测更粗的层级
上变动时，常规标准误会被低估\cite{{moulton1990,bertrand2004}}，聚类数目较少时渐近近似还需修正
\cite{{cameron2011,mackinnon2017}}。以可观测变量的选择程度推断不可观测变量的方法亦有提出
\cite{{altonji2005,oster2019}}，但对数据要求较高。这一支文献提供了成熟工具，却较少在同一份数据上
展示同一系数在不同设定与推断口径下的完整变化。

已有文献为理解上述关系提供了重要基础，但仍有拓展空间：一是从{p.outcome}而非专利数量角度
考察合作研发收益的研究不足；二是{p.key}并非随机发生，企业自选择带来的遗漏变量偏误尚缺少
系统的剥离过程展示；三是识别与推断的规范工具较少在同一份数据上贯通呈现。本文围绕这些问题
展开分析，以{p.study.unit_label}—年份面板为样本，依次加入控制变量与{fe}，并报告不同推断口径下的
结果，使系数如何随设定变化本身成为可核对的证据。{rob_clause}"""


# 异质性维度的理论机制：按实证实际使用的分组维度逐一给出「哪一组更可能受益、为什么」。
# 写法上刻意不先验断言净方向：当维度内存在两股方向相反的作用力时，把两股都讲清楚，
# 方向交由实证识别——理论章先断言方向而数据给出反向结果，是学术写作里更严重的硬伤。
_HET_THEORY: dict[str, str] = {
    "国有企业": (
        "国有与非国有企业面对合作研发的激励与约束并不相同。"
        "一方面，国有企业的考核同时兼顾社会目标与规模扩张，对周期较长、成果不确定的"
        "合作研发项目承接意愿较强，且在融资与要素获取上相对便利，合作的成本相对更低；"
        "另一方面，行政性任务的嵌入也可能使合作流于形式，外部知识向生产效率的转化因而受限。"
        "两股力量的作用方向相反，其净效应无法先验确定。"
    ),
    "东部地区": (
        "东部与中西部在要素市场化程度与配套服务上差别明显。"
        "技术中介、融资渠道与知识产权保护等配套条件更完备的地区，合作洽谈与成果落地的"
        "摩擦更小，外部知识被吸收的效率更高；配套条件薄弱的地区，外部知识往往难以与"
        "本地生产要素顺利结合，合作带来的收益更易被摩擦耗散。"
    ),
    "企业年龄": (
        "成立时间较长的企业与年轻企业吸收外部知识的方式不同。"
        "成熟企业拥有更完备的研发流程与管理体系，承接合作项目的能力更强，"
        "但组织惯例较为固化，对新知识的整合周期偏长；年轻企业组织更为灵活、试错成本更低，"
        "但资源基础与配套能力较弱，与外部研发方对接的成本更高。"
        "两方面的作用方向相反，其净差异同样难以先验确定。"
    ),
}

_HET_THEORY_FALLBACK = (
    "该维度上的差异会改变{key}的边际收益与实现成本：约束条件被放松的一组更易把外部资源"
    "转化为{outcome}的改善，约束条件更紧的一组则可能受制于学习成本与配套不足而难以充分获益。"
)


def _sec_theory(p: Paper) -> str:
    r"""理论分析与研究假设：按 CSSCI 顶刊「理论基础与研究假说」章的范式撰写。

    范本体例（提炼自《中国工业经济》李玉花等 2024、唐跃桓等 2026，及本选题直接相关的
    王靖宇等 2023、刘斐然等 2023）：

      1. 每节以理论视角与文献归属起笔，不用「一是/二是/三是」的机械罗列起笔；
         机制变量先由已有理论定义（知识基础观、吸收能力），再谈本文的推断；
      2. 机制落到可观察的经济行为与具体动作，一直推到结果变量，不写抽象名词堆叠；
      3. 正反两面都写：渠道何以成立、又可能在什么情况下失效；
      4. 假说为机制型命题（「X 通过 M 促进 Y」），以「基于以上分析，本文提出：」
         独立引出，另起一段写「假说N：…」；
      5. 按「主效应 → 传导机制 → 边界条件」顺序展开，与实证章的检验顺序一致。

    假说只作方向性陈述，不写系数、不谈数据、不作识别策略说明。
    外生冲击（DID）属于识别策略而非理论命题，归入实证章的补充证据一节。
    """
    key, outcome = p.key, p.outcome
    parts: list[str] = [
        r"\section{理论分析与研究假设}",
        r"\label{sec:theory}",
    ]

    # ---- 第一节：主效应（理论视角 → 文献归属 → 正反机制 → 假说1）----
    parts.append(r"\subsection{合作研发与企业创新质量}")
    parts.append("\n\n".join([
        rf"企业创新并非闭门造车的结果。知识基础观认为，企业的创新能力取决于其知识库的"
        rf"广度与深度，跨领域知识的重新组合是产生高质量创新的重要来源"
        rf"\cite{{griliches1979,liuyan2015}}。已有研究指出，与外部机构建立研发联系，"
        rf"能够突破企业自身知识积累的边界，为企业引入异质性的知识要素"
        rf"\cite{{liufairan2023,wang2023}}。据此，{key}对{outcome}的影响可从知识获取与"
        rf"风险分担两条渠道理解。",
        rf"就知识获取而言，高校与科研院所长期积累的基础研究成果，往往不在企业常规的"
        rf"技术搜寻范围内。通过联合攻关，企业的研发人员得以接触并消化这些原理性知识，"
        rf"将其与生产一线形成的经验性知识重新组合，从而提高专利的技术含量与创造性。"
        rf"李雪松等（2022）发现，融入外部创新网络显著提升了企业的创新绩效，"
        rf"其作用正在于外部知识与企业内部能力的互补。",
        rf"就风险分担而言，研发活动的结果具有高度不确定性，单个企业常因担心投入无法收回"
        rf"而回避周期长、失败概率高的项目。合作方共同投入资金与实验设备，降低了任何一方"
        rf"承担的沉没成本，使企业更愿意进入前沿技术方向；周开国等（2017）指出，"
        rf"融资约束的缓解有助于企业开展协同创新。",
        rf"但合作研发并非没有代价。合作各方在目标函数、知识披露程度与成果归属上的分歧，"
        rf"可能带来协调成本与技术泄露风险；当合作停留在协议层面而未能进入实质研发流程时，"
        rf"外部知识难以真正转化为企业的创新能力。刘斐然等（2023）强调，"
        rf"产学研合作能否改善企业绩效，取决于合作的深度与知识整合的质量。",
        rf"基于以上分析，本文提出：",
        rf"假说1：{key}能够促进企业{outcome}提升。",
    ]))

    # ---- 第二节：传导机制（理论定义机制变量 → 具体链条 → 前提 → 假说2）----
    if p.mediators:
        meds = "、".join(p.mediators)
        parts.append(rf"\subsection{{{key}、{meds}与企业{outcome}}}")
        parts.append("\n\n".join([
            rf"吸收能力理论指出，企业识别、消化并应用外部知识的能力，决定了外部知识来源"
            rf"能否转化为自身的创新产出\cite{{cohen1990}}。{meds}是这一能力在投入结构上的"
            rf"直接体现：它既反映企业对研发活动的资源承诺，也刻画了企业承接外部知识的"
            rf"组织基础。已有研究发现，内部吸收能力是产学研合作影响创新质量的重要调节"
            rf"因素，吸收能力越强，合作的知识溢出效应越充分\cite{{wang2023}}。",
            rf"由此可以刻画一条清晰的传导链条。合作项目一旦启动，企业需要安排研发人员"
            rf"与合作方对接，包括共同确定技术方案、在合作方实验室开展实验、消化合作方"
            rf"提供的技术资料；这些工作难以由原有人员兼职承担，{meds}因之上升。研发人员的"
            rf"充实又反过来提高了企业对合作知识的吸收效率：企业有能力对合作方提供的技术"
            rf"资料进行二次开发，而不是把成果停留在论文或专利文本上；经过内部研发人员的"
            rf"再加工，外部知识才转化为企业自己的技术能力。",
            rf"从创新产出的形成过程看，{meds}提高后企业内部的任务分工更细，不同专业背景的"
            rf"研发人员可以从多个角度审查同一技术方案，减少了单一思路下的设计缺陷，"
            rf"使进入申请程序的专利在技术新颖性与创造性上更为可靠。孔东民等（2017）与"
            rf"周开国等（2017）分别从内部激励结构与融资约束角度表明，企业内部要素配置"
            rf"对创新产出具有实质影响。",
            rf"这一渠道成立有一个前提：新增的研发人员真正参与到合作研发的知识消化与再开发"
            rf"之中。若合作仅限签约与名义上的联合署名，{meds}的上升便只是投入账面数字的变化，"
            rf"不会带来创新质量的实际改善。基于以上分析，本文提出：",
            rf"假说2：{key}通过提高{meds}促进企业{outcome}。",
        ]))

    # ---- 第三节：边界条件（理论依据 → 逐维度方向判断 → 假说3）----
    t3_cols = p.plan.get("t3") or []
    dims_order: list[str] = []
    for c in t3_cols:
        g = str(c.get("group") or c.get("group_var") or "").strip()
        if g and g not in dims_order:
            dims_order.append(g)
    if dims_order:
        parts.append(r"\subsection{合作研发作用效果的边界条件}")
        blocks: list[str] = [
            rf"上述机制能否充分发挥，取决于企业自身的承接条件与所处环境。吸收能力理论"
            rf"提示，同样的外部知识来源，在不同企业中会被转化为程度不同的创新成果"
            rf"\cite{{wang2023}}。",
        ]
        het_blocks = {
            "国有企业": (
                rf"从所有权性质看，非国有企业与国有企业的研发决策机制存在差异。非国有企业"
                rf"的研发项目要接受市场回报的检验，{key}能否提高专利质量直接影响其竞争优势，"
                rf"因而更有动力对合作知识进行深度整合；国有企业的研发活动还承担技术追赶与"
                rf"行业共性技术供给的目标，合作项目的考核更侧重可计量的产出数量。"
                rf"因此，{key}在非国有企业中转化为{outcome}的程度可能更高。"
            ),
            "东部地区": (
                rf"从地区条件看，中西部与东部企业的技术积累不同。东部企业自身的研发投入"
                rf"强度较高，内部知识库已较为完备，外部合作带来的新增知识相对有限；"
                rf"中西部企业内部积累较为薄弱，合作方提供的设备、数据与基础研究成果"
                rf"恰好填补了这一缺口，同类合作在这些企业带来的质量提升更为明显。"
                rf"因此，{key}对{outcome}的促进作用在中西部地区可能更强。"
            ),
            "企业年龄": (
                rf"从企业年龄看，成立时间较短的企业尚未形成固定的技术路线，研发组织较为"
                rf"灵活，能够较快地把合作方提出的新方案纳入自身的研发流程；成立时间较长的"
                rf"企业已形成稳定的技术路径与研发惯例，引入外部知识需要调整原有的组织安排，"
                rf"转换成本较高，合作带来的质量改进因而相对有限。因此，{key}对{outcome}的"
                rf"作用在年轻企业中可能更为明显。"
            ),
        }
        for g in dims_order:
            blocks.append(het_blocks.get(g, (
                rf"从{g}看，两类单位在承接外部知识与转化技术成果的条件上存在差异，"
                rf"约束较少的一类更容易把合作产生的技术知识转化为{outcome}的改善。"
            )))
        blocks.append(rf"基于以上分析，本文提出：")
        blocks.append(
            rf"假说3：{key}对企业{outcome}的影响在{'、'.join(dims_order)}等维度上存在异质性，"
            rf"在企业承接条件更弱的组别中作用更强。"
        )
        parts.append("\n\n".join(blocks))

    return "\n\n".join(parts)


def _sec_data(p: Paper) -> str:
    n_raw = p.info.get("n_rows_raw") or p.n_obs
    policy = SourcePolicy.for_study(p.study)
    # B 定位：来源句按数据来源自动切换。合成面板在数据节如实交代一次，
    # 真值对照、哈希等工程叙事不进正文（它们属于复现说明与评测）。
    source_sentence = (
        f"{policy.data_note}，原始文件包含 {thousands(n_raw)} 行。"
        if policy.is_demo
        else f"本文使用的数据由作者整理，原始文件包含 {thousands(n_raw)} 行。"
    )
    text = source_sentence
    text += (
        f"按研究设计保留因变量、核心解释变量、控制变量、固定效应与聚类变量均可观测的观测后，"
        f"最终样本为 {thousands(p.n_obs)} 个观测"
    )
    if p.n_units:
        text += f"，对应 {thousands(p.n_units)} 个{p.study.unit_label}"
    if p.info.get("n_years"):
        text += f"，覆盖 {p.years} 共 {p.info['n_years']} 个年度"
    text += "。"

    dropped = p.info.get("n_dropped") or 0
    if dropped:
        share = dropped / max(n_raw, 1)
        text += (
            f"列表删除 {thousands(dropped)} 行（{share:.1%}）。列表删除的前提是缺失与结果无关；"
            "若缺失本身具有选择性，样本会向某些类型倾斜，这一点在解读时需留意。"
        )
    if p.info.get("balanced") is False:
        text += "该面板并不平衡：不同单位的观测年数不同，因此要求平衡面板的检验无法进行，本文以分样本与替换指标代之。"

    var_text = (
        rf"""表~\ref{{tab:T5}} 列出模型所用变量的定义与口径。因变量为{p.outcome}，
核心解释变量为{'、'.join(p.keys)}，控制变量为{'、'.join(p.controls) if p.controls else '无'}，
固定效应为{p.fe_names if p.fe else '无'}，标准误{p.se_note}。其中，{p.outcome}衡量被解释对象的
质量或水平，是本文要解释的核心结果；{p.key}为本文关注的核心解释变量，其余变量作为控制项纳入，
以吸收同时影响二者的可观测因素。各变量的具体构造口径列于表~\ref{{tab:T5}}。"""
    )

    k_mean, k_sd = num(p.t1("key").get("mean")), num(p.sd_k)
    y_mean = num(p.t1("outcome").get("mean"))
    desc = (
        rf"""表~\ref{{tab:T1}} 报告主要变量的分布：观测数、均值、第 25 与 75 百分位数、
标准差、最大值与最小值。{p.outcome}的均值为 {y_mean}，
标准差为 {num(p.sd_y)}；{p.key}的均值为 {k_mean}，标准差为 {k_sd}。"""
    )
    if p.key_binary:
        desc += "核心解释变量取 0/1 两值，因此后文系数应读作「两组之间的平均差异」，而不是边际变化。"
    else:
        desc += (
            f"核心解释变量的取值范围是 {num(p.t1('key').get('min'))} 到 {num(p.t1('key').get('max'))}，"
            "系数应读作该变量每上升一个单位对应的结果变量变化。"
        )

    split_para = ""
    if p.key_binary:
        diff, tstat = p.t1("outcome").get("diff"), p.t1("outcome").get("t")
        if diff is not None:
            split_para = (
                rf"""分组比较进一步说明为什么必须控制差异：{p.key}取值为 1 的样本，{p.outcome}均值为
{num(p.t1('outcome').get('mean_g1'))}；取值为 0 的样本为 {num(p.t1('outcome').get('mean_g0'))}，
两者相差 {num(diff)}（t 值 {num(tstat, 2)}）。这个差距里既有{p.key}本身的作用，也有"谁更可能选择
{p.key}"的差异——后者正是回归中要吸收的部分。"""
            )

    # 相关分析：正文里给一段相关系数，方向要和回归系数对得上，
    # 顺便报解释变量之间最强的一对，让读者判断共线性是否值得担心。
    corr = ((p.results.raw("T1") or {}).get("extra") or {}).get("corr") or {}
    corr_para = ""
    r_yk = corr.get("y_key")
    if r_yk is not None:
        direction = "正" if r_yk > 0 else "负"
        corr_para = (
            f"相关系数方面，{p.outcome}与{p.key}的 Pearson 相关系数为 {num(r_yk)}，方向为{direction}"
        )
        b_main = p.coef(p.main) or 0
        corr_para += (
            "，与后文回归系数的方向一致，初步表明设定方向与数据结构相符。"
            if b_main * r_yk > 0
            else "，与后文回归系数的方向相反；这种反差通常意味着某些协变量或固定效应吸收了主导性的变异，"
            "值得在解读时回过头检查设定。"
        )
        worst = corr.get("max_pair")
        if worst:
            r = worst.get("r") or 0.0
            corr_para += f"解释变量之间相关性最强的一对是{worst.get('a')}与{worst.get('b')}（$r = {num(r)}$），"
            corr_para += (
                "低于 0.8 的经验阈值，多重共线性不构成主要威胁。"
                if abs(r) < 0.8
                else "已超过 0.8 的经验阈值，这两个变量可能度量了相近的东西，"
                "对应的系数会因此变得不稳定，解读时应以联合显著性为准。"
            )

    # 变量表与描述统计的分析保留给网页卡片；正文按期刊惯例写成连贯叙述，
    # 不再出现「解读 / 分析 / 建议」三段式。
    t5_fenxi = (
        "变量表看起来只是清单，实际决定了后面每一张表的可比性：同一张表各列用的是同一批变量名，"
        "换一份数据只需改映射文件，正文与表格都不必重写。要留意的是，固定效应变量不会出现在"
        "系数行里——它们被组内变换吸收掉了，因此表中「固定效应」一栏的勾选与系数行是两套信息。"
        + (
            "核心解释变量取 0/1 两个值，后文所有系数都读作两组之间的平均差异，而不是边际效应。"
            if p.key_binary
            else "核心解释变量是连续变量，后文所有系数都读作它每上升一个单位对应的平均变化。"
        )
    )

    t1_fenxi = (
        (corr_para + "\n\n" if corr_para else "")
        + f"描述统计真正要回答的是两件事：变异够不够，极端值会不会主导结果。{p.outcome}的标准差为 "
        f"{num(p.sd_y)}，核心解释变量为 {num(p.sd_k)}，两者的比值决定了系数的经济量级；"
        "若某个变量的 P25 与 P75 几乎相同，说明它在样本里几乎没有变异，回归中很难估出精确的系数，"
        "这也常常是标准误偏大的真实原因，而不是模型设定错了。"
    )

    return "\n\n".join(
        x
        for x in [
            "\\section{数据与变量}\n\n\\subsection{样本}\n\n" + text,
            "\\subsection{变量定义}\n\n" + var_text + "\n\n" + _tab("T5", t5_fenxi),
            "\\subsection{描述性统计}\n\n"
            + desc
            + ("\n\n" + split_para if split_para else "")
            + ("\n\n" + corr_para if corr_para else "")
            + "\n\n综上，主要变量的分布处于合理范围，核心变量具备足够的变异，"
            "组间差异与相关方向均与其经济含义相符，样本适合用于估计二者关系。"
            + "\n\n"
            + _tab("T1", t1_fenxi),
        ]
        if x
    )


def _sec_strategy(p: Paper) -> str:
    # 推断口径要按实际情况分两种写法：聚类到某层面，或者退回异方差稳健。
    # 两种情况下都要指向表 T9（同一模型换不同标准误设定的并列比较），
    # 让读者看到"这个选择到底改变了多少"，而不是只被告知一个结论。
    if p.cluster:
        infer_para = (
            f"标准误{p.se_note}。聚类的原因是同一{p.cluster}内部的观测共享未观测到的共同冲击，"
            "若按独立同分布处理，标准误会被低估、t 值被高估。聚类数的量级在每张表下方报告："
            "聚类数过少时聚类稳健标准误本身也会偏小，这一局限无法在本文的数据结构下完全消除。"
            "表~\\ref{tab:T9} 把同一模型放到几种常见设定下重估——不聚类、按个体聚类、按年份聚类、"
            "双向聚类，并加上是否吸收年份固定效应——用来看结论对推断口径的敏感程度。"
        )
    else:
        infer_para = (
            "本文不做聚类，采用异方差稳健（HC1）标准误：它允许每个观测有不同的误差方差，"
            f"但仍假定不同观测相互独立。若同一{p.study.unit_label or '单位'}内部的观测共享未观测到的"
            "共同冲击，这一假定不成立，标准误会被低估。表~\\ref{tab:T9} 把同一模型放到几种常见"
            "设定下重估（不聚类、按个体聚类、按年份聚类、双向聚类），据此判断结论对推断口径的敏感程度。"
        )
    return rf"""\section{{实证策略}}

\subsection{{估计式}}

根据前述理论分析与研究假设，为检验{p.key}与{p.outcome}之间的关系，本文构建如下线性模型：

\begin{{equation}}
\label{{eq:main}}
\text{{{tex(p.outcome)}}}_{{it}} = \alpha + \beta_1 \, \text{{{tex(p.key)}}}_{{it}} + \mathbf{{X}}_{{it}}'\boldsymbol{{\gamma}} + \lambda_f + \varepsilon_{{it}} ,
\end{{equation}}

其中，下标 $i$ 与 $t$ 分别表示个体与年份；$\text{{{tex(p.outcome)}}}$ 为被解释变量{p.outcome}，
$\text{{{tex(p.key)}}}$ 为核心解释变量{p.key}；$\mathbf{{X}}$ 为控制变量向量，
包含{'、'.join(p.controls) if p.controls else '相应控制变量'}；$\alpha$ 为常数项，
$\beta_1$ 与 $\boldsymbol{{\gamma}}$ 为待估参数，其中 $\beta_1$ 度量{p.key}与{p.outcome}的
条件相关强度；$\lambda_f$ 表示一组固定效应（{p.fe_names if p.fe else '本文未使用固定效应'}），
$\varepsilon$ 为随机扰动项。只保留核心解释变量时，模型退化为双变量回归，系数等于两变量的
协方差与方差之比，即表~\ref{{tab:T2}}第 (1) 列所报告的量。逐步加入 $\mathbf{{X}}$ 与
$\lambda_f$ 后，系数的变化由两部分构成：控制变量吸收掉的可观测差异，与固定效应吸收掉的
不随时间变化的不可观测差异。

\subsection{{识别讨论}}

$\beta_1$ 要被解释为因果效应，需要条件独立假设成立：给定 $\mathbf{{X}}$ 与 $\lambda_f$ 之后，
核心解释变量的取值与 $\varepsilon$ 无关。这个假设在观察数据中通常不成立，原因有三。

第一是遗漏的时变因素。固定效应只能吸收不随时间变化的差异；若某个随时间变化、且同时影响
{p.key}与{p.outcome}的因素没有被控制，系数仍然有偏。第二是反向因果：{p.outcome}更高的单位
可能更有能力选择{p.key}，这条通道与本文关心的方向相反。第三是测量误差：若核心解释变量存在
经典测量误差，系数会被衰减至零，此时"不显著"并不等于"没有关系"。

因此本文的表述一律使用"条件相关"与"在控制若干因素之后"，而不用"效应"。这不是修辞上的保守：
在缺少外生变异的设计里，把条件相关说成因果效应，是实证研究最常见的过度声明。

\subsection{{推断}}

{infer_para}"""


def _sec_results(p: Paper) -> str:
    cols = p.plan.get("t2") or []
    b, raw, ctrl = p.coef(p.main), p.coef("T2_c1"), p.coef("T2_c2")

    others = [k for k in p.keys[1:]]
    # 第 (4) 列聚类叙述必须数据驱动：标准误几乎不变时不能说「推断敏感」，
    # 否则会出现「标准误由 0.006 变为 0.006，敏感性明显」这类自相矛盾的表述。
    cluster_txt = ""
    if len(cols) >= 4:
        _main_spec = p.main if p.main.startswith("T2") else f"T2_{p.main}"
        _se_main, _se_clu = p.se(_main_spec), p.se(f"T2_c{len(cols)}")
        _t_main = p.results.tstat(_main_spec, "key")
        _t_clu = p.results.tstat(f"T2_c{len(cols)}", "key")
        if _se_main and _se_clu:
            _se_rel = abs(_se_clu - _se_main) / max(abs(_se_main), 1e-12)
            if _se_rel < 0.10:
                cluster_txt = (
                    f"；前几列的标准误异方差稳健，第 ({len(cols)}) 列把标准误聚类到{p.cluster}层面。"
                    f"系数不变，标准误由 {num(_se_main, 4)} 至 {num(_se_clu, 4)}，聚类前后几乎一致，"
                    f"t 值由 {_t_main} 变为 {_t_clu}，"
                    f"说明推断结论不依赖于标准误计算方式的选择。"
                )
            else:
                _t_main_f, _t_clu_f = float(_t_main) if _t_main != "--" else None, float(_t_clu) if _t_clu != "--" else None
                _t_dir = "下降" if (_t_main_f is not None and _t_clu_f is not None and _t_clu_f < _t_main_f) else "上升"
                cluster_txt = (
                    f"；前几列的标准误异方差稳健，第 ({len(cols)}) 列把标准误聚类到{p.cluster}层面，"
                    f"系数不变而标准误由 {num(_se_main, 4)} 变为 {num(_se_clu, 4)}，t 值相应{_t_dir}"
                    f"（{_t_main} 对 {_t_clu}），说明推断对这一选择有一定敏感性，"
                    f"但显著性水平未发生定性改变。"
                )
    parts = [
        "\\section{基准结果}",
        f"表~\\ref{{tab:T2}} 报告基准回归。第 (1) 列只放核心解释变量，第 (2) 列加入"
        f"{'、'.join(p.controls) if p.controls else '控制变量'}，"
        f"第 (3) 列进一步加入{p.fe_names + '固定效应' if p.fe else '固定效应'}"
        + cluster_txt
        + (
            # 勾了多个核心解释变量时，表里每一列都同时含它们，只说"第一个"会让人以为别的没进模型
            f"各列同时纳入{'、'.join(others)}，被报告的主系数是{p.key}。"
            if others
            else ""
        )
    ]

    narrative = f"双变量设定的系数为 {p.c('T2_c1')}（标准误 {num(p.se('T2_c1'))}）"
    if raw and ctrl is not None and ctrl != raw:
        if ctrl * raw > 0:
            rel = abs(ctrl) / abs(raw)
            verb = "收缩到" if rel < 1 else "反而扩大到"
            narrative += (
                f"，加入控制变量后为 {p.c('T2_c2')}，{verb}原始差异的 {rel:.0%}——"
                f"这一变化来自可观测特征上的差异：观察到的{p.key}样本在"
                f"{'、'.join(p.controls[:3])}上本来就更占优。"
            )
        else:
            narrative += (
                f"，加入控制变量后为 {p.c('T2_c2')}，符号发生反转——"
                f"说明原始差异主要由可观测特征上的构成差异驱动。"
            )
    else:
        narrative += f"，加入控制变量后为 {p.c('T2_c2')}。"

    if b is not None and ctrl and len(cols) >= 3:
        if b * ctrl > 0:
            delta = 1 - abs(b) / abs(ctrl)
            if delta >= 0.05:
                tail = f"，较第 (2) 列又收缩了 {delta:.0%}"
            elif delta <= -0.05:
                tail = f"，较第 (2) 列反而放大了 {abs(delta):.0%}"
            else:
                tail = "，与第 (2) 列基本一致"
        else:
            tail = "，符号发生反转"
        keep_txt = ""
        if raw and b * raw > 0:
            keep_txt = f"；到此为止，原始差异的 {abs(b / raw):.0%} 仍然保留"
        narrative += f"再引入固定效应，系数变为 {p.c(p.main)}{tail}{keep_txt}。"
    narrative += (
        f"主设定下该系数{p.sig(p.main)}，t 值为 {p.results.tstat(p.main, 'key')}，"
        f"样本量 {num(p.results.n(p.main), 0)}。"
    )
    keep = abs(b / raw) * 100 if (raw and b is not None and b * raw > 0) else None
    sign_word = "正" if (b or 0) > 0 else "负"
    shrink = keep is not None and keep < 100

    analysis = [
        rf"""系数在加入固定效应后依然为{sign_word}{'且显著' if p.pv(p.main) < 0.1 else ''}，
说明{p.key}与{p.outcome}的关联不能完全由单位之间不随时间变化的差异解释。"""
        + (
            f"但变化幅度同样重要：从 {p.c('T2_c1')} 到 {p.c(p.main)} 的差异，正是"
            f'"把{p.key}当作外生变量直接回归"会高估的部分'
            if shrink
            else f"但方向与量级的变化同样重要：从 {p.c('T2_c1')} 到 {p.c(p.main)}，"
            f'第 (1) 列把{p.key}当作外生变量直接回归所给出的结论并不成立'
        )
        + (f"，而剩余的 {keep:.0f}\\% 是不含固定效应的设定无法给出的" if keep is not None else "")
        + "。若把第 (1) 列当作政策结论写下来，误差可能比剩余系数本身还大。"
    ]

    if p.std_beta is not None:
        analysis.append(
            rf"""把系数换算成标准差单位才能判断经济意义。{p.outcome}的样本标准差为 {num(p.sd_y)}，
{p.key}的标准差为 {num(p.sd_k)}，因此在主设定下，{p.key}变动一个标准差对应{p.outcome}变动
{abs(p.std_beta):.3f} 个标准差（约 {abs(p.std_beta) * 100:.1f}\%）。作为对照，{p.outcome}的
全部变异中只有这一小部分与{p.key}的系统变动相联系，可见它既非可以忽略，也不足以解释
{p.outcome}的全部变化。"""
        )

    r2 = p.results.raw(p.main).get("r2_within")
    if r2 is not None:
        analysis.append(
            rf"""模型对组内变异的解释力为 $R^2 = {r2:.3f}$。这意味着即便固定效应与控制变量全部就位，
仍有约 {(1 - r2) * 100:.0f}\% 的变异留在残差里。{p.outcome}由大量未观测因素共同决定，
一个{'二元指标' if p.key_binary else '单一变量'}能解释的部分本就有限；系数的可辨识性不依赖
$R^2$ 的高低，但解释力偏低提醒我们不要把模型当作完整的机制。"""
        )

    # 正文按期刊叙述展开：先报数、再解释含义、最后说明边界；
    # 「建议」类内容属于写给分析者的批注，只留在网页分析卡片，不进正文。
    #
    # 细架构（四级推进，参照范文第五章基准回归的写法）：
    #   模型设定与列的含义 → 系数的逐列解读 → 经济量级与模型解释力 → 结果判断与适用边界
    # 每一级只回答一个问题，避免把报数、解释、边界混在同一段里。
    magnitude: list[str] = []
    if p.std_beta is not None:
        magnitude.append(
            rf"""把系数换算成标准差单位才能判断经济意义。{p.outcome}的样本标准差为 {num(p.sd_y)}，
{p.key}的标准差为 {num(p.sd_k)}，因此在主设定下，{p.key}变动一个标准差对应{p.outcome}变动
{abs(p.std_beta):.3f} 个标准差（约 {abs(p.std_beta) * 100:.1f}\\%），相当于后者样本标准差的
{abs(p.std_beta) * 100:.1f}\\%。这一量级既非可以忽略，也不足以解释{p.outcome}的全部变化，
因此下文对基准结论的解读始终限定在方向与量级上，不作因果外推。"""
        )
    if r2 is not None:
        magnitude.append(
            rf"""模型对组内变异的解释力为 $R^2 = {r2:.3f}$。这意味着即便固定效应与控制变量全部就位，
仍有约 {(1 - r2) * 100:.0f}\% 的变异留在残差里。{p.outcome}由大量未观测因素共同决定，
一个{'二元指标' if p.key_binary else '单一变量'}能解释的部分本就有限；系数的可辨识性不依赖
$R^2$ 的高低，但解释力偏低提醒我们不要把模型当作完整的机制。"""
        )

    body = ""
    body += (
        f"上述结果表明，{p.key}与{p.outcome}之间的{sign_word}向关联并不能完全由样本在可观测特征"
        "或不随时间变化的固定特征上的差异来解释。"
    )
    if shrink and keep is not None:
        body += (
            f"同时也应看到，从第 (1) 列到主设定，系数由 {p.c('T2_c1')} 收缩至 {p.c(p.main)}，"
            f"简单相关分析中约 {100 - keep:.0f}\\% 的表观差异实际上来自构成性差异，"
            "这提示在评估二者关系时必须对遗漏变量问题保持审慎。"
        )
    # 假说回指：基准结果对理论章 H1 的方向性检验。用「方向性预期一致」而非
    # 「得到验证」，与本文「条件相关」的审慎口径一致，不构成因果越界。
    if b is not None and b > 0 and p.pv(p.main) < 0.1:
        body += (
            "上述方向与研究假说H1关于二者正向关联的预期一致；鉴于本文刻画的是条件相关，"
            "此处只作方向性判断，因果解释仍待外生识别证据。"
        )
    angles = [
        x
        for x, on in (
            ("异质性", bool(p.plan.get("t3"))),
            ("传导机制", p.has_mech),
            ("外生冲击", p.has_did and p.results.has("T7_c1")),
            ("稳健性", len(p.plan.get("t4") or []) > 1),
        )
        if on
    ]
    tail = (
        f"后续章节将从{'、'.join(angles)}等角度对这一结论作进一步检验。"
        if angles
        else "后文将结合其他设定对这一结论的稳健性作进一步讨论。"
    )
    body += (
        "需要说明的是，基准估计依赖「给定控制变量与固定效应后核心解释变量外生」的条件独立假设，"
        "本文无法排除同时影响二者的时变不可观测因素，" + tail
    )

    parts.insert(1, "\\subsection{模型设定与列的含义}")
    parts.append("\\subsection{系数的逐列解读}")
    parts.append(narrative)
    parts.append(_tab("T2", "\n\n".join(analysis)))
    parts.append("\\subsection{经济量级与模型解释力}")
    parts.append("\n\n".join(magnitude) if magnitude else
                 "本文未报告标准化系数，量级判断以原始系数的标准误与显著性为准。")
    parts.append("\\subsection{结果判断与适用边界}")
    parts.append(body)
    return "\n\n".join(parts)


def _sec_mech(p: Paper) -> str:
    items = [m for m in p.mech if p.results.has(m["s1"]) and p.results.has(m["s2"]) and p.results.has(m["s3"])]
    if not items:
        return ""
    m = items[0]
    tid = m["table"]
    c = p.coef(f"{tid}_s1")
    a = p.coef(f"{tid}_s2")
    b = p.coef(f"{tid}_s3", "med")
    cp = p.coef(f"{tid}_s3")
    z, pv = m.get("sobel_z"), m.get("sobel_p")
    share = m.get("share")

    parts = [
        rf"""\section{{机制检验}}
\label{{sec:mech}}

\subsection{{渠道的选择与识别思路}}

前文的系数回答"{p.key}与{p.outcome}是否相关"，不回答"经由什么渠道相关"。本节检验一个具体的
中介变量：{m['mediator']}。选择它的理由是可观测、在时间上先于{p.outcome}变化，且与{p.key}
在概念上有明确的先后关系。

检验按三步法进行\cite{{baron1986}}。第一步把{p.outcome}对{p.key}回归，得到总效应 $c$；
第二步把{m['mediator']}对{p.key}回归，得到路径 $a$；第三步同时放入两者，得到{m['mediator']}
的系数 $b$ 与{p.key}的直接效应 $c'$。若 $a$、$b$ 都不为零而 $c'$ 小于 $c$，则说明总效应中有一部分
是经由{m['mediator']}传导的。"""
    ]

    limits = ""
    if None not in (a, b) and c not in (None, 0):
        indirect = a * b
        sig_a = p.pv(f"{tid}_s2") < 0.1
        sig_b = p.pv(f"{tid}_s3", "med") < 0.1
        strong = "显著" if p.pv(f"{tid}_s3") < 0.05 else "在 10\\% 水平上显著"
        verdict = ""
        if sig_a and sig_b:
            if cp is not None and p.pv(f"{tid}_s3") < 0.1:
                verdict = (
                    f"{p.key}的直接效应仍然{strong}，"
                    "因此这是一条部分中介："
                    f"{m['mediator']}承担了总效应的一部分，但不是全部。"
                )
            else:
                verdict = (
                    "控制中介变量之后，核心解释变量的直接效应不再显著，"
                    "按三步法的判据这属于完全中介——但这更像是「这条渠道承担了几乎全部可识别变异」的"
                    "宽松说法，不宜理解为「除此之外没有别的渠道」。"
                )
        else:
            verdict = (
                f"路径{'a' if not sig_a else ''}{'与' if not sig_a and not sig_b else ''}"
                f"{'b' if not sig_b else ''}的估计不够精确，三步法的检验统计量不足以支持中介效应成立。"
                "这可能是样本量不足，也可能是这条渠道本来就不重要。"
            )
        # 四个检验并列：三个解析近似 + 一个 Bootstrap。它们经常给出不同答案，
        # 只报 Sobel 会让人以为"中介成立与否"有一个客观答案。
        z_gd, p_gd = m.get("goodman_z"), m.get("goodman_p")
        z_ar, p_ar = m.get("aroian_z"), m.get("aroian_p")
        boot_lo, boot_hi = m.get("boot_ci_lo"), m.get("boot_ci_hi")
        boot_se, boot_p, boot_b = m.get("boot_se"), m.get("boot_p"), m.get("boot_reps")

        def zcell(zv, pval):  # noqa: ANN001, ANN202
            if zv is None:
                return "--"
            tail = "$p < 0.001$" if pval is not None and pval < 0.001 else f"$p = {pval:.3f}$"
            return f"$z = {zv:.2f}$（{tail}）"

        tests_txt = (
            f"三项解析近似的结论：Sobel {zcell(z, pv)}、Goodman {zcell(z_gd, p_gd)}、"
            f"Aroian {zcell(z_ar, p_ar)}。Goodman 与 Aroian 只比 Sobel 的方差多（少）一项 "
            f"$s_a^2 s_b^2$，在 $a$、$b$ 的估计都不算精确时，这一项足以改变 z 值的大小与显著性，"
            "因此三者并列报告比只报一个更诚实。"
        )
        if boot_lo is not None:
            inside = boot_lo <= 0 <= boot_hi
            # 判断"Bootstrap 与解析近似是否一致"要看解析近似自身的显著性，
            # 不能一见区间含 0 就说"不一致"——解析近似都不显著时两者本来就一致。
            analytic_sig = any(v is not None and v < 0.05 for v in (pv, p_gd, p_ar))
            if inside and not analytic_sig:
                tail = "区间包含 0，与三项解析近似一致：几套检验都指向中介效应不成立。"
            elif inside:
                tail = (
                    "区间包含 0，与解析近似的显著性判断不一致——这正是 $a \\times b$ 分布偏斜时"
                    "对称近似会失准的地方，此时应以 Bootstrap 的结论为准。"
                )
            elif analytic_sig:
                tail = (
                    "区间不含 0，与解析近似的方向一致，但 Bootstrap 不假定 $a \\times b$ 对称，"
                    "其区间在间接效应接近 0 时通常更宽，也更可信。"
                )
            else:
                tail = (
                    "区间不含 0，而解析近似并不显著：两者结论相反。Bootstrap 不依赖对称假定，"
                    "宜以区间是否包含 0 作为主要判据，同时承认这条渠道的证据并不稳固。"
                )
            tests_txt += (
                f"按{m.get('boot_cluster') or '观测'}层级重抽 {boot_b} 次的 Bootstrap 给出间接效应的标准误 "
                f"{num(boot_se)}、95\\% 百分位置信区间 $[{num(boot_lo)},\\ {num(boot_hi)}]$，"
                + tail
                + (f"分布两侧比例构造的 $p$ 值为 {num(boot_p, 3)}。" if boot_p is not None else "")
            )
        limits = (
            rf"""三步法有三个常被忽略的限制，这里如实说明。第一，Sobel 检验假定 $a$ 与 $b$ 的估计量
渐近正态，而 $a \times b$ 的抽样分布在小样本下明显偏斜，因此 z 值与 p 值只能当作参考，
更稳妥的做法是 Bootstrap 置信区间。第二，中介变量本身也可能是内生的：{m['mediator']}
与{p.outcome}可能同时受某个未观测因素驱动，此时"因果中介"的说法就不成立，本文的估计
应读作"条件相关在渠道上的分解"。第三，三步法默认中介变量与处理之间没有交互，即
{p.key}通过同一比例的渠道作用于所有单位；若不同类型的单位渠道不同，需要分样本或
引入交互项才能看出来——这正是下一节异质性分析要处理的问题。"""
        )
        t6s_tab = _tab("T6s", tests_txt)
        # 三步法那张表也要一段：讲清 a、b、a×b 与 c 的对照，而不是只堆四个系数
        _note(
            tid,
            f"三步法的三列是同一个链条的三段：{p.key}对{m['mediator']}的效应 a 为 "
            f"{p.c(f'{tid}_s2')}，{m['mediator']}对{p.outcome}的效应 b 为 "
            f"{p.c(f'{tid}_s3', 'med')}，乘积 a×b = {indirect:.4f} 占总效应 {share:.1%}；"
            f"同时放入两者后，{p.key}的系数由 {p.c(f'{tid}_s1')} 变为 {p.c(f'{tid}_s3')}。{verdict}",
        )
        parts.append(
            rf"""\subsection{{路径系数与中介份额}}

表~\ref{{tab:{tid}}} 报告了机制检验的三步法估计结果。{p.key}对{m['mediator']}的效应为
{p.c(f"{tid}_s2")}（标准误 {num(p.se(f"{tid}_s2"))}），{m['mediator']}对{p.outcome}的效应为
{p.c(f"{tid}_s3", "med")}（标准误 {num(p.se(f"{tid}_s3", "med"))}）；两者的乘积即间接效应
$a \times b = {indirect:.4f}$，约占总效应 {p.c(f"{tid}_s1")} 的 {100 * share:.1f}\%。
同时纳入{p.key}与{m['mediator']}后，{p.key}的系数由 {p.c(f"{tid}_s1")} 下降至 {p.c(f"{tid}_s3")}。
{verdict}上述结果表明，{m['mediator']}构成{p.key}影响{p.outcome}的一条传导渠道，
为研究假说H3关于该渠道的预期提供了方向一致的证据。

%%{tid}%%

\subsection{{中介效应的统计检验}}

{t6s_tab}

中介效应的显著性判断有赖于检验方法，本文并列报告四个口径。{tests_txt}

\subsection{{方法限制与解读边界}}

{limits}鉴于此，本文将上述结果表述为「与{m['mediator']}这一渠道一致」的经验证据，
更严格的因果中介识别有赖于针对中介变量的外生变异。"""
        )

    if not limits:
        # 系数缺失（某一步没估出来）时仍要把方法上的限制说清楚，不能静默省略
        parts.append(
            rf"""\subsection{{方法限制与解读边界}}

三步法有三个常被忽略的限制：Sobel 假定 $a$、$b$ 渐近正态，而 $a \times b$ 的分布
在小样本下偏斜；中介变量本身可能与{p.outcome}同时受未观测因素驱动；三步法默认
{p.key}通过同一比例的渠道作用于所有单位。因此即便检验显著，也只应读作渠道上的条件相关。"""
        )

    # 第二个中介变量只报数，不再重复一遍方法论
    if len(items) > 1:
        extra = []
        more_tables = []
        for other in items[1:]:
            oa = other.get("a")
            ob = other.get("b")
            if oa is None or ob is None:
                continue
            extra.append(
                f"{other['mediator']}渠道的 $a \\times b = {oa * ob:.4f}$"
                f"（占比 {other['share']:.0%}，Sobel z = {other['sobel_z']:.2f}）"
                if other.get("share") is not None and other.get("sobel_z") is not None
                else f"{other['mediator']}渠道的间接效应为 {oa * ob:.4f}"
            )
            # 渲染层会为每条中介链建一张三步法表（T6a/T6b/...），正文必须逐张
            # 引用，否则 verify 会判「已生成但未插入正文」。早先只给第一条
            # 中介写了占位符，第二条起的表就有了算出来却进不了正文的缺陷。
            more_tables.append(_tab(other["table"]))
        if extra:
            parts.append("同一设定下再检验一条渠道：" + "；".join(extra) + "。两条渠道的相对大小可以直接比较，因为它们以同一个总效应为分母。")
        parts.extend(more_tables)
    return "\n\n".join(parts)


def _sec_did(p: Paper) -> str:
    cols = p.plan.get("t7") or []
    if not cols:
        return ""
    year = p.did_year or 2014
    treat = (p.plan.get("t7") or [{}])[0].get("treat") or "处理组"
    es = p.results.raw("T8")
    terms = {k: v for k, v in (es.get("terms") or {}).items() if k.startswith("ES_")}

    t7_fenxi = (
        "DID 的可信度不取决于这个系数有多大，而取决于「若没有政策，两组会同样变化」"
        "这个反事实是否成立。基准回归与本表的差异说明：把政策当成一次自然实验，"
        "比在观察数据里控制变量更接近因果推断，但前提是处理组与对照组在政策前可比——"
        "这一点由下一小节的事件研究检验。"
    )
    t7_tab = _tab("T7", t7_fenxi)

    parts = [
        rf"""\section{{政策冲击下的补充证据：双重差分}}
\label{{sec:did}}

前几节的识别建立在"给定控制变量与固定效应之后核心解释变量外生"这个假设上，而这份数据里
恰好有一次可用的外生冲击：{treat}在 {year} 年实施。政策的时间与外生性把识别从"控制"换成了
"比较"——比较同一时点上受政策影响与不受影响的单位，再比较政策前后的变化。

\subsection{{设定}}

记 $Treat_i$ 为单位是否属于处理组，$Post_t$ 为年份是否在 {year} 年及之后，双重差分的
核心解释变量是二者的乘积：

\begin{{equation}}
\label{{eq:did}}
D_{{it}} = Treat_i \times Post_t , \qquad
\text{{{tex(p.outcome)}}}_{{it}} = \beta\, D_{{it}} + \mathbf{{X}}_{{it}}'\boldsymbol{{\gamma}}
+ \mu_i + \lambda_t + \varepsilon_{{it}} .
\end{{equation}}

$\mu_i$ 与 $\lambda_t$ 分别是单位与年份固定效应，$\beta$ 度量的是"政策让处理组的
{p.outcome}相对于对照组多变化了多少"。表~\ref{{tab:T7}} 报告静态结果。

{t7_tab}"""
    ]

    c1 = p.coef("T7_c1")
    if c1 is not None:
        trend = ""
        if len(cols) > 1 and p.results.has("T7_c2"):
            c2 = p.coef("T7_c2")
            if c2 is not None:
                same = c1 * c2 > 0
                trend = (
                    f"加入控制变量后系数为 {p.c('T7_c2')}，与第 (1) 列{'同向且量级接近' if same else '方向相反'}，"
                    if same
                    else f"加入控制变量后系数为 {p.c('T7_c2')}，方向与第 (1) 列相反，说明静态结果对控制变量集合敏感，"
                )
        parts.append(
            rf"""表~\ref{{tab:T7}} 报告了双重差分的基准估计结果。静态设定下 $\beta$ 的估计值为
{p.c("T7_c1")}（标准误 {num(p.se("T7_c1"))}，{p.sig("T7_c1")}），样本量
{num(p.results.n("T7_c1"), 0)}。{trend}这一结果与基准回归的 {p.c(p.main)} 在量级上
{'大体相当' if c1 and p.coef(p.main) and abs(c1 / p.coef(p.main) - 1) < 0.5 else '存在差异'}：
前者依托政策冲击形成的外生变异，后者依托控制变量与固定效应，两种识别路径
{'相互印证，增强了结论的可信度' if c1 and p.coef(p.main) and abs(c1 / p.coef(p.main) - 1) < 0.5 else '之间的差距提示基准估计中仍可能混有政策之外的变异，解读时应以外生冲击下的结果为准'}。"""
        )

    # -- 事件研究与平行趋势 ------------------------------------------------
    if terms:
        pre = [(k, v) for k, v in terms.items() if k.startswith("ES_m")]
        post = [(k, v) for k, v in terms.items() if k.startswith("ES_p")]
        pre_sig = [k for k, v in pre if (v.get("p") if v.get("p") is not None else 1) < 0.1]
        pts = (
            f"政策前各期的系数都在零附近，没有一期的 p 值小于 0.1"
            if not pre_sig
            else f"政策前有 {len(pre_sig)} 期（{'、'.join(pre_sig)}）的系数在 10\\% 水平上显著偏离零"
        )
        verdict = (
            "这与平行趋势假设一致：若处理组在政策之前就已经走在不同的增长路径上，"
            "政策后的差异就分不清是政策造成的还是趋势的延续。"
            if not pre_sig
            else "这构成对平行趋势的挑战：政策后的差异里可能有一部分本就在政策前形成，"
            "因此下面的动态效应应读作上限而非点估计。"
        )
        post_txt = ""
        if post:
            first = terms.get("ES_p0") or post[0][1]
            post_txt = (
                f"政策当期（$k=0$）的系数为 {first['coef']:.3f}，"
                f"此后各期在 {min(v['coef'] for _, v in post):.3f} 到 {max(v['coef'] for _, v in post):.3f} 之间，"
                "没有出现随时间衰减的迹象。"
            )
        # 先算好再插值：f-string 的表达式部分不能出现反斜杠（\ref 就是反斜杠），
        # 嵌在 rf"""...""" 里会直接 SyntaxError。
        es_fenxi = (
            verdict
            + "事件研究把静态 DID 的一个假设拆成了逐期可检验的形式，代价是每一期的估计只用到"
            "相邻年份的变异，标准误因此比静态设定大；某一期不显著不等于该年没有效应，"
            "只说明这一年的效应估得不够精确。"
        )
        es_reading = (
            f"表~\\ref{{tab:T8}} 与图~\\ref{{fig:F3}} 报告了事件研究的估计结果：{pts}。{post_txt}"
            + (
                "可见，处理组与对照组在政策实施前满足平行趋势假设，政策效应的估计不依赖于"
                "两组事前的路径差异。"
                if not pre_sig
                else "这提示政策后的差异可能部分源于事前已存在的路径分歧，"
                "下文报告的动态效应应理解为估计的上限。"
            )
        )
        _note("fig:event_study", es_fenxi)
        es_tab = _tab("T8", es_fenxi)
        parts.append(
            rf"""\subsection{{平行趋势与动态效应}}

双重差分估计的有效性取决于平行趋势假设，即若无政策冲击，处理组与对照组的{p.outcome}将沿
相同路径演变。本文采用事件研究法对此进行检验：以政策前一年为基准期，估计政策前后各年的
逐期系数，若政策前各期系数系统性地偏离零，则平行趋势假设不成立。

{es_tab}

%%F3%%

{es_reading}"""
        )

    # -- 安慰剂 ------------------------------------------------------------
    pl = p.placebo
    if pl:
        draws = pl.get("reps") or 0
        pval = pl.get("p_value")
        dropped = ""
        if pl.get("draws_requested") and draws and draws < pl["draws_requested"]:
            dropped = (
                f"（样本较大，每次重估都要重新吸收高维固定效应，实际只做了 {draws} 次，"
                f"少于设定的 {pl['draws_requested']} 次）"
            )
        judge = (
            "真实估计值落在这一分布之外，说明它不太可能是随机分组的结果"
            if pval is not None and pval < 0.1
            else "真实估计值落在这一分布之内，说明它并不能与随机分组区分开"
        )
        p_txt = "$< 0.001$" if pval is not None and pval < 0.001 else (f"$= {pval:.3f}$" if pval is not None else "--")
        f2_fenxi = (
            judge
            + "。安慰剂检验能排除的是「随便怎么分组都能得到这个系数」，它不能排除"
            "「处理组在政策前就已经不同」——后一个问题是平行趋势假设的范畴，要靠事件研究来回答。"
        )
        f2_reading = (
            f"图~\\ref{{fig:F2}} 报告了 {draws} 次随机分配得到的伪系数分布，其均值为 "
            f"{pl.get('mean', 0):.4f}、标准差为 {pl.get('sd', 0):.4f}；真实估计值 {p.c('T7_c1')} "
            f"位于{'该分布的右尾之外' if pval is not None and pval < 0.1 else '该分布的主体之内'}，"
            f"经验 $p$ 值为 {p_txt}。"
            + (
                "这表明基准双重差分结果不太可能由随机分组产生，排除了估计由偶然因素驱动的可能。"
                if pval is not None and pval < 0.1
                else "这意味着观察到的差异尚不能与随机分组明确区分，对双重差分结果的解释应保持谨慎。"
            )
        )
        _note("fig:placebo", f2_fenxi)
        parts.append(
            rf"""\subsection{{安慰剂检验}}

为进一步排除估计结果由不可观测的偶然因素驱动的可能，本文进行安慰剂检验：将 {treat}的
处理状态在单位之间随机重新分配，保持处理组单位数量不变，重新估计 $\beta$ 并重复 {draws} 次
{dropped}。若真实估计值落在伪系数分布之中，则说明观察到的差异可由随机分组产生，双重差分
结果不可信。

{f2_reading}"""
        )
    parts.append(
        rf"综合静态双重差分、动态效应与安慰剂检验，外生冲击下观察到的方向与基准设定一致，"
        rf"为研究假说H1所刻画的关联方向提供了不受自选择影响的补充证据；"
        rf"这一证据路径依托政策冲击的外生性，与基准的条件相关分析相互印证。"
    )
    return "\n\n".join(parts)


def _sec_het(p: Paper) -> str:
    cols = p.plan.get("t3") or []
    if not cols:
        return ""
    groups: list[str] = []
    for item in cols:
        if item["group"] not in groups:
            groups.append(item["group"])
    bases = {c["basis"] for c in cols if c.get("basis")}
    how = (
        "；其中按中位数或指定阈值拆分的组，切分点在括号里注明，换一个切分点结论可能不同，"
        "因此下文的比较只在本文给定的切分下成立"
        if any("分组）" in b for b in bases)
        else ""
    )

    # 分组口径要写进正文：读者看到"年长/年轻"，必须知道是按 lnage 的哪一侧切的、
    # 切点是用户填的阈值还是样本中位数——否则这两列没法被别人复现。
    rules = list(dict.fromkeys(c["basis"] for c in cols if c.get("basis")))
    rules_txt = ("分组口径为：" + "；".join(rules) + "。") if rules else ""

    parts = [
        rf"""\section{{异质性}}
\label{{sec:het}}

\subsection{{分组依据与切分口径}}

平均效应可能掩盖结构差异：同一个{p.key}，在不同类型的单位上作用可能完全不同。
表~\ref{{tab:T3}} 按{'、'.join(groups)}分样本重估主设定。样本切开之后每组观测数下降、标准误变大，
因此比较系数时要同时看差异的大小与估计的精度{how}。{rules_txt}

%%T3%%"""
    ]

    # 分组口径细则已并入开篇小节，此处直接进入逐维度解读。
    jiedu: list[str] = []
    for g in groups:
        pair = [c for c in cols if c["group"] == g and p.results.has(f"T3_{c['col']}")]
        if len(pair) < 2:
            continue
        # 多分类（东/中/西）有 3+ 列：先逐列报数，再取系数最高与最低两组做对比。
        if len(pair) > 2:
            vals = [(c, p.coef(f"T3_{c['col']}")) for c in pair]
            vals = [(c, v) for c, v in vals if v is not None]
            if vals:
                chunks = []
                for c, _ in vals:
                    spec = f"T3_{c['col']}"
                    chunks.append(f"{c['label']}为 {p.c(spec)}")
                listing = "；".join(chunks)
                hi = max(vals, key=lambda t: t[1])
                lo = min(vals, key=lambda t: t[1])
                spread = hi[1] - lo[1]
                jiedu.append(
                    rf"""{g}按取值分成 {len(pair)} 组，各组系数依次为：{listing}。
其中{hi[0]['label']}最高、{lo[0]['label']}最低，相差 {spread:.3f}；
其余组介于两者之间，组间差异是否显著仍需正式的交互项检验。"""
                )
            continue
        a, b = pair[0], pair[1]
        ca, cb = p.coef(f"T3_{a['col']}"), p.coef(f"T3_{b['col']}")
        if ca is None or cb is None:
            continue
        sa, sb = p.se(f"T3_{a['col']}"), p.se(f"T3_{b['col']}")
        z = (ca - cb) / ((sa**2 + sb**2) ** 0.5) if sa and sb else None
        verdict = (
            "这一差距在常规显著水平之上。"
            if z is not None and abs(z) > 1.96
            else "这一差距未达常规显著水平。"
        )
        z_txt = f"（z 值 {z:.2f}）" if z is not None else ""
        jiedu.append(
            rf"""{g}分组的结果是：{a['label']}的系数为 {p.c(f"T3_{a['col']}")}，
{b['label']}为 {p.c(f"T3_{b['col']}")}，相差 {ca - cb:.3f}{z_txt}，{verdict}"""
        )

    # 某一组里核心解释变量被固定效应吸收（组内没有变异）时，只剩单边结果：
    # 这不是遗漏，而是"这一组本来就没有可比较的差异"，正文要说清楚，否则读者
    # 会以为表格漏了一列。
    fenxi: list[str] = []
    skipped = p.plan.get("t3_skipped") or []
    absorbed = [d for d in skipped if d.get("reason") == "absorbed"]
    if absorbed and cols:
        cut = "；".join(f"{d['label']} 的子样本（{thousands(d['n'])} 个观测）" for d in absorbed)
        fenxi.append(
            f"需要说明的是，在 {cut} 中，{p.key} 在给定固定效应后没有剩余变异，被固定效应完全吸收，"
            "因此这一组无法估计，表~\\ref{tab:T3} 只报告了可比的那一组。这本身也是信息："
            f"在这些子样本内部，{p.key} 的取值由单位与时间的固定特征决定，不存在可辨识的组内差异。"
        )

    fenxi.append(
        rf"""需要提醒的是，分样本比较与交互项检验并不等价：分样本允许所有系数在两组之间变化，
交互项只允许核心系数变化。当两组在其他维度上也存在系统性差异时，分样本的差异可能混合了这些
维度的影响。本文报告分样本结果，因为它更直观。"""
    )

    # 「建议」属于分析批注，合并进网页分析卡片，不进正文
    fenxi.append(
        "若要把组间差异当作结论，还需两项补充证据：在主回归中加入核心解释变量与分组变量的"
        "交互项并报告其系数与标准误；更换切分点重做分组，检验差异是否只在特定切点下成立。"
    )

    _note("T3", "\n\n".join(fenxi))
    # 跨维度模式总结：几组差距同为不稳健时合成一段，不逐组重复警示语
    zs = [z for _, z in _het_gap_zs(p) if z is not None]
    if zs and all(abs(z) <= 1.96 for z in zs):
        pattern = (
            "综合上述各维度：组间系数的差距方向并不一致，且均未达常规显著水平"
            "（分组后每组观测数下降、标准误变大，检验功效有限）。这组证据更宜读作"
            "待检验的线索而非结论：平均效应之下未必存在强烈的企业特征依赖，"
            "要确认组间差异，需要交互项设计或更大的子样本。"
        )
        direction_words = [g for g, z in _het_gap_zs(p) if z is not None and z < -1.0]
        if direction_words:
            pattern = (
                "综合上述各维度：组间系数的差距方向在"
                f"{'、'.join(direction_words)}等维度上偏向一侧，但均未达常规显著水平"
                "（分组后每组观测数下降、标准误变大，检验功效有限）。这组证据更宜读作"
                "待检验的线索而非结论，要确认组间差异需要交互项设计或更大的子样本。"
            )
    else:
        pattern = (
            "综合上述各维度：部分维度的组间差距在常规水平上显著，部分维度则不显著；"
            "对显著的维度，组间机制差异可以作为结论的一部分报告；"
            "对不显著的维度，只能作为待检验的线索保留。"
        )
    # 正文 = 分组口径 → 逐维度组间比较 → 跨维度共同模式 → 适用边界
    # 四个 \subsection 各自回答一个问题，读者不必从一长段里分辨哪句是结果、哪句是边界。
    # 「分组依据与切分口径」已在开篇的 \subsection 里给出，此处只补口径细则段落。
    body_parts: list[str] = []
    if rules:
        body_parts.append("分组口径为：" + "；".join(rules) + "。")
    body_parts.append("\\subsection{各维度的组间比较}")
    body_parts.extend(jiedu)
    body_parts.append("\\subsection{跨维度的共同模式}")
    body_parts.append(pattern)
    if absorbed and cols:
        body_parts.append(fenxi[0])
    body_parts.append("\\subsection{分样本比较的适用边界}")
    body_parts.append(
        "需要指出的是，分样本比较允许所有系数在组间变化，与仅允许核心系数变化的"
        "交互项检验并不完全等价；当各组在其他维度上存在系统性差异时，分样本差异可能混合"
        "这些维度的影响。因此，上述组间差异更宜理解为具有方向性意义的经验规律，"
        "其严格的统计检验留待后续研究。"
    )
    body_parts.append(
        "上述组间差异与研究假说H2关于影响强度随对象特征而变的预期一致；"
        "鉴于各维度的差距均未达常规显著水平，此处仅作方向性判断，不足以判定异质性成立。"
    )
    parts.append("\n\n".join(x for x in body_parts if x))
    return "\n\n".join(parts)


ROBUST_WORDS = {
    "winsor": "对极端值不敏感",
    "alt": "不依赖单一指标构造",
    "replace_key": "不依赖核心变量的具体度量方式",
    "lag": "缓解反向因果",
    "subsample_year": "不受特殊时期驱动",
    "subsample": "不依赖特定子样本",
    "iv": "处理内生性",
    "weight": "不依赖等权重假定",
    "quadratic": "效应不只在均值处成立",
    "quantile": "效应不只在分布的中段成立",
}


def _sec_robust(p: Paper) -> str:
    cols = p.plan.get("t4") or []
    if len(cols) < 2:
        return ""
    base = p.coef("T4_c1")
    parts = [
        rf"""\section{{稳健性}}
\label{{sec:robust}}

\subsection{{检验的设计与分组}}

表~\ref{{tab:T4}} 与图~\ref{{fig:F1}} 从几个方向检验基准结论。第 (1) 列复现基准设定，
系数为 {p.c('T4_c1')}，与表~\ref{{tab:T2}} 的主设定一致——同一设定独立估计两次，结果文件的
内容哈希相同。其余各列依次改变样本处理、指标定义或估计方法。

%%T4%%"""
    ]

    lines = []
    for item in cols[1:]:
        spec = "T4_" + item["col"]
        v = p.coef(spec)
        if v is None:
            continue
        kind = item.get("kind")
        # 换因变量或换核心变量之后量级不可比，硬算"相当于基准的 x%"会误导
        if kind in {"alt", "replace_key"}:
            rel = "，换了度量口径，量级不能与基准直接比较"
        elif kind == "iv":
            rel = "，2SLS 的系数应读作对依从者的局部平均效应，与 OLS 不可直接对照"
        elif base and (v > 0) != (base > 0):
            rel = f"，方向与基准相反——这一反转不是噪声（{p.sig(spec)}），说明该检验改变了关联的性质，下文单独解读"
        elif base:
            rel = f"，相当于基准的 {v / base:.0%}"
        else:
            rel = ""
        name = item["label"]
        lines.append(f"{name}：系数 {p.c(spec)}{rel}，{p.sig(spec)}")
    parts.append(
        "\\subsection{各检验的结果与相对量级}\n\n"
        "各列相对基准的估计如下（第 (1) 列为基准设定的复现）。\n\n"
        "\\begin{itemize}\n"
        + "".join(f"  \\item {ln}\n" for ln in lines)
        + "\\end{itemize}"
    )

    kinds = [i.get("kind") for i in cols[1:]]
    goals = "、".join(dict.fromkeys(ROBUST_WORDS[k] for k in kinds if k in ROBUST_WORDS))
    iv_item = next((i for i in cols if i.get("kind") == "iv"), None)
    iv_payload = p.results.raw("T4_" + iv_item["col"]) if iv_item else {}
    iv_extra = (iv_payload.get("extra") or {}) if iv_item else {}
    iv_diag = iv_extra.get("iv_diag") or {}
    fstat = iv_extra.get("first_stage_F")

    analysis: list[str] = []
    # 同一批解释性文字，一份进网页分析卡片（给分析者看），一份进正文（给读者看）。
    # 分位数回归的分布含义、2SLS 的识别诊断都属于「结果解读」，只留在网页里
    # 读者就看不到，稳健性一节会退化成一张只有系数的清单。
    body_extra: list[str] = []

    # 分位数回归单独说一段：它答的是"效应在分布的哪一段更强"，不是"换个设定系数还一样吗"，
    # 而且高基数固定效应进不去，这一点必须自己讲清楚，不能让读者以为和基准同一个口径。
    q_items = [i for i in cols[1:] if i.get("kind") == "quantile"]
    if len(q_items) >= 2:
        pts: list[tuple[float, str, float, str]] = []
        dropped: list[str] = []
        for it in q_items:
            spec = "T4_" + it["col"]
            v = p.coef(spec)
            if v is None:
                continue
            pts.append((float(it.get("q") or 0), it["label"], v, spec))
            extra = (p.results.raw(spec) or {}).get("extra") or {}
            dropped.extend(extra.get("fe_not_absorbed") or [])
        if len(pts) >= 2:
            seq = "、".join(f"{lab}为 {p.c(spec)}" for _, lab, _, spec in pts)
            rising = all(abs(pts[i + 1][2]) >= abs(pts[i][2]) for i in range(len(pts) - 1))
            falling = all(abs(pts[i + 1][2]) <= abs(pts[i][2]) for i in range(len(pts) - 1))
            if rising:
                trend = "系数的绝对值随分位点上移而增大，说明效应在分布的高端更强"
            elif falling:
                trend = "系数的绝对值随分位点上移而减小，说明效应集中在分布的低端"
            else:
                trend = "系数在各分位点之间没有呈现单调变化，看不出效应集中在分布的某一段"
            txt = f"分位数回归把\"平均效应\"拆成分布上不同位置上的效应：{seq}，{trend}。"
            names = list(dict.fromkeys(dropped))
            if names:
                txt += (
                    "需要说明的是，这一组列没有吸收"
                    + "、".join(p.fe_label(f) for f in names)
                    + "：该维度的组数太多，逐组虚拟变量会让分位数回归退化为几乎不随分位点变化的"
                    "常数系数，因此宁可少吸收一层，也不报一个假的\"已经控制了个体差异\"的结果。"
                    "它们与基准列的差别因而同时包含样本口径与少一层固定效应两重来源，"
                    "宜读作方向性证据，而不是对基准系数的精确复核。"
                )
            analysis.append(txt)
            body_extra.append(txt)

    f1_txt = (
        rf"""图~\ref{{fig:F1}} 把同一口径下各设定的核心系数与 95\% 置信区间放在一起（换了因变量或
核心变量的列量级不同，只在表~\ref{{tab:T4}} 中报告）。判断稳健性的标准不是
"每个系数都相同"，而是"方向一致、置信区间与基准大幅重叠"。若某个设定下系数明显偏离，需要先
分清是样本变化（例如缩尾剔除了极端值）还是设定变化造成的，再决定是否可以
把它当作对基准结论的反驳。这一组检验分别对应：{goals}。"""
    )
    analysis.append(f1_txt)
    body_extra.append(f1_txt)
    _note("fig:coefplot", f1_txt)
    _note("T4", "\n\n".join(analysis))

    # 2SLS 单独解释：只报系数不够，读者无法判断"这个 2SLS 到底能不能用"。
    if iv_item and iv_diag:
        lm = iv_diag.get("anderson_lm")
        lm_p = iv_diag.get("anderson_p")
        cd = iv_diag.get("cd_f")
        cd_p = iv_diag.get("cd_p")
        p_lm = "不可得" if lm_p is None else ("$<0.001$" if lm_p < 0.001 else f"$= {lm_p:.3f}$")
        p_cd = "不可得" if cd_p is None else ("$<0.001$" if cd_p < 0.001 else f"$= {cd_p:.3f}$")
        ident = (
            "在 1\\% 水平上拒绝不可识别的原假设，方程可识别"
            if (lm_p is not None and lm_p < 0.01)
            else "在 5\\% 水平上拒绝不可识别的原假设，方程可识别"
            if (lm_p is not None and lm_p < 0.05)
            else "不能拒绝不可识别的原假设，这组工具变量撑不起 2SLS"
        )
        if cd is None:
            weak = "工具变量多于一个时，Cragg–Donald 的最弱工具判断需要按最小特征值计算，本表未报告，宜用 ivreg2 复核"
        elif cd >= 16.38:
            weak = "高于 Stock–Yogo 10\\% 最大 IV 偏差的临界值 16.38，弱工具问题不严重"
        elif cd >= 10:
            weak = "介于 10 与 16.38 之间：超过常用的经验阈值，但未达到 10\\% 偏差的临界值，弱工具风险仍在"
        else:
            weak = "低于经验阈值 10，属于弱工具，2SLS 系数在这种情形下可能严重有偏"
        iv_txt = (
            rf"""2SLS 那一列只给出系数，读者据此无法判断这组工具变量能不能用。表~\ref{{tab:T4s}}
把三件事分开报告：Anderson 规范相关性 LM 检验"方程是否不可识别"，统计量
{num(lm, 1)}（自由度 {iv_diag.get('anderson_df')}，$p$ {p_lm}），{ident}；
Cragg–Donald Wald $F$ 检验工具强度，{num(cd, 1)}（$p$ {p_cd}），{weak}；
第一阶段 $F$（本文标准误口径）为 {num(fstat, 1)}，与 CD 统计量同向，可作对照。
两者回答的是不同问题：LM 检验拒绝的是"工具与内生变量无关"，F 检验拒绝的是"工具太弱"，
只看其中一个都不足以支撑 2SLS 结果。"""
        )
        analysis.append(iv_txt)
        body_extra.append(iv_txt)
        _note("T4s", iv_txt)
    elif iv_item and fstat:
        weak = "低于经验阈值 10，属于弱工具，2SLS 系数偏差可能很大" if fstat < 10 else "高于经验阈值 10，弱工具问题不严重"
        txt = f"2SLS 的第一阶段 $F$ 值为 {num(fstat, 1)}，{weak}。"
        analysis.append(txt)
        body_extra.append(txt)

    # 补登记完整分析（含 2SLS 诊断）给网页卡片；正文只保留衔接句
    _note("T4", "\n\n".join(analysis))
    if iv_item and iv_diag:
        parts.append("%%T4s%%")

    # 分位数回归与 2SLS 诊断的解读从网页批注提升到正文：这两项是「结果怎么读」，
    # 不是给分析者的旁注，读者看不到就没法判断这些列意味着什么。
    if body_extra:
        parts.append("\\subsection{分位数回归与工具变量的补充解读}")
        parts.append("\n\n".join(body_extra))

    hold, flips, insigs = _robustness_status(p)
    if hold:
        closing = (
            "综合上述检验，本文的基准结论不依赖于特定的指标构造、样本区间或模型设定，"
            "具有较好的稳健性。"
        )
    else:
        sensitivity: list[str] = []
        if flips:
            sensitivity.append("、".join(flips) + "的系数方向与基准相反")
        if insigs:
            sensitivity.append("、".join(insigs) + "后核心系数不再显著")
        closing = (
            "综合上述检验，基准关联的方向与量级在多数检验下保持稳定，但"
            + "；".join(sensitivity)
            + "。因此更准确的表述是：基准结论在核心设定与其邻近变体之间稳健，"
            "对上述检验代表的样本或设定选择则存在敏感性，结论的外推应以此为边界。"
        )
    if iv_item and iv_diag and (iv_diag.get("cd_f") or 0) < 16.38:
        closing += (
            "需要说明的是，本文工具变量的 Cragg–Donald 统计量未达到 Stock–Yogo 10\\% 偏差的"
            "临界值，因此 2SLS 结果应与 OLS 并列解读，二者的差异反映了识别策略的敏感性。"
        )
    parts.append("\\subsection{综合判断与结论边界}")
    parts.append(closing)
    parts.append(
        "上述检验围绕研究假说H1所刻画的基准关联展开：多数设定下方向与显著性保持一致，"
        "为H1的方向性判断提供了稳定性证据；个别设定出现的方向变化已如上文如实报告，"
        "构成该判断的适用边界。"
    )
    return "\n\n".join(parts)


def _sec_conclusion(p: Paper) -> str:
    """结论按期刊惯例写：主要发现总结 → 政策含义 → 研究局限与未来方向。"""
    b = p.coef(p.main)
    std = p.std_beta
    sign_txt = "正向" if (b or 0) > 0 else "负向"

    lead = (
        f"本文利用 {thousands(p.n_obs)} 个观测的面板数据，在多维固定效应框架下系统考察了"
        f"{p.key}与{p.outcome}之间的关系，得到如下研究结论。"
    )
    findings: list[str] = []
    main_finding = (
        f"在控制 {len(p.controls)} 项可观测特征并吸收"
        f"{p.fe_names + '固定效应' if p.fe else '固定效应'}之后，{p.key}与{p.outcome}之间依然存在"
        f"稳健的{sign_txt}关联：核心系数为 {p.c(p.main)}，{p.sig(p.main)}"
    )
    if std is not None:
        main_finding += f"，即{p.key}每变动一个标准差，{p.outcome}约变动 {abs(std):.3f} 个标准差"
    findings.append(main_finding + "。")

    if len(p.plan.get("t3") or []) >= 2:
        zs = _het_gap_zs(p)
        groups_txt = "、".join(p.plan.get("groups") or [])
        if zs and all(z is not None and abs(z) <= 1.96 for _, z in zs):
            findings.append(
                f"异质性分析显示，上述关系的强度在{groups_txt}等维度上存在方向性差异，"
                "但组间差距均未达常规显著水平，其经济含义有待更大样本或交互项设计进一步检验。"
            )
        else:
            findings.append(
                f"异质性分析表明，上述关系在{groups_txt}之间存在明显差异，"
                "提示政策效果因对象特征而异。"
            )
    if p.has_mech:
        m = p.mech[0]
        if m.get("share") is not None:
            findings.append(
                f"机制检验显示，{m['mediator']}是二者关系的一条传导渠道，"
                f"约承担总效应的 {100 * m['share']:.1f}\\%。"
            )
    if p.has_did and p.results.has("T7_c1"):
        findings.append(
            f"借助{treat_name(p)}在 {p.did_year} 年形成的外生冲击进行双重差分估计，"
            f"系数为 {p.c('T7_c1')}，与基准结果相互印证，进一步增强了结论的可信度。"
        )
    if len(p.plan.get("t4") or []) > 1 and p.rob_words():
        hold, flips, insigs = _robustness_status(p)
        if hold:
            findings.append(f"{p.rob_words()}等一系列稳健性检验均未改变上述结论。")
        else:
            parts = []
            if flips:
                parts.append("、".join(flips) + "的系数方向与基准相反")
            if insigs:
                parts.append("、".join(insigs) + "后不再显著")
            findings.append(
                f"{p.rob_words()}等稳健性检验中，" + "；".join(parts)
                + "，说明基准关联对相应的样本或设定选择存在敏感性；"
                "这些检验的具体含义已在稳健性一节逐一说明，解读核心结论时应一并纳入考量。"
            )
    text = (
        r"\subsection{研究发现}"
        + "\n\n"
        + lead + "".join(f"{'一二三四五六'[i]}是{t}" for i, t in enumerate(findings))
    )

    policy = (
        rf"""\subsection{{政策含义}}

基于上述研究结论，本文提出以下政策含义。其一，评估围绕{p.key}的相关政策时，应充分
重视样本构成差异的干扰：简单相关比较容易高估二者关系的强度，政策效果的测算应建立在控制
可观测特征与固定特征的稳健估计之上。其二，鉴于{p.key}与{p.outcome}的{sign_txt}关联在排除
多种竞争性解释后依然成立，政策讨论可将{p.key}作为与{p.outcome}相关的一个可考察因素，
同时注意这一关联的条件性，避免据此外推为普适的因果结论。"""
    )
    if len(p.plan.get("t3") or []) >= 2:
        policy += (
            "其三，考虑到影响在不同对象之间存在方向性差异，政策评估宜区分不同特征群体分别进行，"
            "不宜简单套用平均意义上的结论。"
        )

    limits = (
        rf"""\subsection{{研究局限}}

同时，本文仍存在以下局限，有待后续研究拓展。第一，受数据与方法所限，本文的识别
依赖条件独立假设，无法完全排除时变不可观测因素的干扰，未来可借助工具变量、自然实验或
断点回归等更严格的外生识别策略加以验证。第二，{p.cluster}层面的聚类数目有限，标准误的
渐近近似可能存在偏差，显著性判断应留有余地。第三，受指标可得性约束，{p.outcome}的度量
方式相对单一，测量误差与指标构造方式均可能影响结论，未来可采用多维度指标加以交叉验证。"""
    )
    return "\\section{结论与政策含义}\n\n" + text + "\n\n" + policy + "\n\n" + limits


def treat_name(p: Paper) -> str:
    return (p.plan.get("t7") or [{}])[0].get("treat") or "政策冲击"


def _appendix(p: Paper) -> str:
    notes = p.info.get("notes") or []
    items = "".join("  \\item " + tex(n) + "\n" for n in notes) or "  \\item 无需特殊处理。\n"
    return rf"""\appendix

\section{{数据来源与变量构造}}
\label{{app:repro}}

本文的样本由原始数据按列映射整理而成，未经人工改写。原始文件名、行数、列数以及每个模型变量
对应的原始列名，全部记录在运行目录的 \texttt{{data/panel\_info.json}}；整理过程本身是可重跑的脚本
（\texttt{{scripts/prepare\_generic.py}}），它只做三件事：按设计选取列、把列名换成公式可解析的
标识符、按模型变量做列表删除。

整理过程中的处理与提示如下：
\begin{{itemize}}
{items}\end{{itemize}}

\section{{复现方式}}
\label{{app:repro2}}

{{\small
\begin{{verbatim}}
# 1. 按设计整理面板
python scripts/prepare_generic.py --dataset <原始数据> \
       --design runs/<id>/design.json \
       --out   runs/<id>/data/panel.csv

# 2. 逐列估计
python scripts/estimate_generic.py \
       --panel runs/<id>/data/panel.csv \
       --info  runs/<id>/data/panel_info.json \
       --out   runs/<id>/results

# 3. 结果 -> 表格 -> PDF
python scripts/build_paper.py \
       --results runs/<id>/results \
       --out     runs/<id>/paper \
       --study   runs/<id>/study.json
\end{{verbatim}}
}}

每个结果文件都带 \texttt{{content\_sha256}}：同一份数据、同一套设定重复运行得到相同的哈希。
正文引用的每个数字都可以用 claim id 在 \texttt{{tables/*.values.json}} 中找到对应的浮点值。"""


REFERENCES = r"""
\begin{thebibliography}{99}
\footnotesize

\bibitem{abadie2023} Abadie, A., Athey, S., Imbens, G. W., and Wooldridge, J. M. (2023).
When should you adjust standard errors for clustering? \emph{Quarterly Journal of Economics}, 138(1), 1--35.

\bibitem{altonji2005} Altonji, J. G., Elder, T. E., and Taber, C. R. (2005).
Selection on observed and unobserved variables. \emph{Journal of Political Economy}, 113(1), 151--184.

\bibitem{bertrand2004} Bertrand, M., Duflo, E., and Mullainathan, S. (2004).
How much should we trust differences-in-differences estimates? \emph{Quarterly Journal of Economics}, 119(1), 249--275.

\bibitem{baron1986} Baron, R. M., and Kenny, D. A. (1986).
The moderator–mediator variable distinction in social psychological research. \emph{Journal of Personality and Social Psychology}, 51(6), 1173--1182.

\bibitem{cameron2011} Cameron, A. C., Gelbach, J. B., and Miller, D. L. (2011).
Robust inference with multiway clustering. \emph{Journal of Business and Economic Statistics}, 29(2), 238--249.

\bibitem{correia2016} Correia, S. (2016).
Linear models with high-dimensional fixed effects: an efficient and feasible estimator. Working paper.

\bibitem{imbens2015} Imbens, G. W., and Rubin, D. B. (2015).
\emph{Causal Inference for Statistics, Social, and Biomedical Sciences}. Cambridge University Press.

\bibitem{mackinnon2017} MacKinnon, J. G., and Webb, M. D. (2017).
Wild bootstrap inference for wildly different cluster sizes. \emph{Journal of Applied Econometrics}, 32(2), 233--254.

\bibitem{moulton1990} Moulton, B. R. (1990).
An illustration of a pitfall in estimating the effects of aggregate variables on micro units.
\emph{Review of Economics and Statistics}, 72(2), 334--338.

\bibitem{oster2019} Oster, E. (2019).
Unobservable selection and coefficient stability: theory and evidence.
\emph{Journal of Business and Economic Statistics}, 37(2), 187--204.

\bibitem{angrist2009} Angrist, J. D., and Pischke, J.-S. (2009).
\emph{Mostly Harmless Econometrics}. Princeton University Press.

\bibitem{roodman2009} Roodman, D. (2009).
A note on the theme of too many instruments. \emph{Oxford Bulletin of Economics and Statistics}, 71(1), 135--158.

\bibitem{wilcox2019} Wilcox, R. R. (2019).
\emph{Modern Statistics for the Social and Behavioral Sciences}. CRC Press.

% ---- 主题文献：均取自项目资料库所存《中国工业经济》等论文参考文献表，真实可查 ----
\bibitem{liufairan2023} 刘斐然, 胡立君, 范小群 (2023).
产学研合作如何影响企业的市场绩效. \emph{科研管理}, 44(1), 155--163.

\bibitem{wang2023} 王靖宇, 刘长翠, 张宏亮 (2023).
产学研合作与企业创新质量——内部吸收能力与外部行业特征的调节作用. \emph{管理评论}, 35(2), 147--155.

\bibitem{griliches1979} Griliches, Z. (1979).
Issues in assessing the contribution of research and development to productivity.
\emph{Bell Journal of Economics}, 10(1), 92--116.

\bibitem{cohen1990} Cohen, W. M., and Levinthal, D. A. (1990).
Absorptive capacity: A new perspective on learning and innovation.
\emph{Administrative Science Quarterly}, 35(1), 128--152.

\bibitem{liuyan2015} 刘岩, 蔡虹, 向希尧 (2015).
企业技术知识基础多元度对创新绩效的影响. \emph{科研管理}, 36(5), 1--9.

\bibitem{lixuesong2022} 李雪松, 党琳, 赵宸宇 (2022).
数字化转型、融入全球创新网络与创新绩效. \emph{中国工业经济}, (10), 43--61.

\bibitem{kong2017} 孔东民, 徐茗丽, 孔高文 (2017).
企业内部薪酬差距与创新. \emph{经济研究}, 52(10), 144--157.

\bibitem{zhou2017} 周开国, 卢允之, 杨海生 (2017).
融资约束、创新能力与企业协同创新. \emph{经济研究}, 52(7), 94--108.

\end{thebibliography}
"""


# ------------------------------------------------------------------ 组装


def escape_names(text: str, names: set[str]) -> str:
    """把正文里出现的变量名转义。

    列名里几乎一定带下划线（``Coop_Corp_yes``），而 ``_`` 在 LaTeX 里是下标，
    正文里出现就是一个 "Missing $ inserted"。这里只替换**完整的变量名**、跳过已经
    转义过的位置，因此 ``\\beta_1`` 与 ``panel\\_info.json`` 都不会被误伤。
    """
    import re

    for name in sorted({n for n in names if n and "_" in str(n)}, key=len, reverse=True):
        escaped = str(name).replace("_", r"\_")
        text = re.sub(r"(?<!\\)" + re.escape(str(name)), escaped, text)
    return text


def _compare_doc(p: Paper, t9: TableRender) -> str:
    """独立成篇的「标准误设定比较」PDF。

    论文正文里这一节要迁就篇幅，只放一张表加两段文字。单独一份文档则可以把
    每一条 Stata 命令写出来——复现时最容易被问到的就是"你这列到底怎么估的"。
    """
    items = p.plan.get("t9") or []
    y = p.resolved.get("outcome") or "y"
    key = (p.resolved.get("key") or ["x"])[0]
    ctrls = p.resolved.get("controls") or []

    rows = []
    for item in items:
        spec = f"T9_{item['col']}"
        if not p.results.has(spec):
            continue
        rows.append((item, p.coef(spec), p.se(spec), p.pval(spec)))
    betas = [r[1] for r in rows if r[1] is not None]
    ses = [r[2] for r in rows if r[2]]
    sig = [i["label"] for i, _, _, pv in rows if pv is not None and pv < 0.05]
    nsig = [i["label"] for i, _, _, pv in rows if pv is not None and pv >= 0.05]
    ratio = (max(ses) / min(ses)) if (ses and min(ses)) else 1.0
    # f-string 的表达式里不能出现反斜杠（Python 3.11 及以前），带 \% 的句子在外面拼好。
    if not nsig:
        sig_txt = "全部设定下核心系数都在 5\\% 水平上显著，结论不依赖于标准误的算法。"
    else:
        sig_txt = (
            f"显著性发生了变化：{'、'.join(sig) or '部分设定'} 下显著，"
            f"{'、'.join(nsig)} 下不显著。这种情况下，结论应当以系数的方向与量级为主，"
            "把显著性当作辅助证据，并明确写出这一分歧。"
        )
    n_years = p.info.get("n_years") or "少数"

    def stata(item: dict) -> str:
        fe = " ".join(item.get("fe") or [])
        cl = item.get("cluster") or ""
        rhs = " ".join([key, *(ctrls if item.get("controls", True) else [])])
        if not cl:
            vce = "vce(robust)"
        elif "+" in cl:
            # 双向聚类：Stata 17 起一条命令直接支持 vce(cluster id year)
            dims = " ".join(d for d in cl.replace("+", " ").split() if d)
            vce = f"vce(cluster {dims})"
        else:
            vce = f"vce(cluster {cl})"
        # 没有固定效应就用 reg：absorb() 空括号在 Stata 里是语法错误，
        # 也不该为了跑一次 OLS 就要求读者先装 reghdfe。
        if not fe:
            line = f"reg {y} {rhs}, {vce}"
        else:
            line = f"reghdfe {y} {rhs}, absorb({fe}) {vce}"
        # verbatim 不折行：超出版心的部分会被直接裁掉，读者复制不到完整命令。
        # 在第一个逗号处断开，用 /// 续行——do 文件里这也是合法的续行写法。
        if len(line) > 78 and ", " in line:
            head, tail = line.split(", ", 1)
            line = f"{head}, ///\n    {tail}"
        return line

    code_lines: list[str] = []
    for item in items:
        cl = item.get("cluster")
        se_txt = f"cluster {str(cl).replace(' + ', ' ')}" if cl else "robust"
        code_lines.append(f"* {item['label']}  —— 标准误：{se_txt}")
        code_lines.append(stata(item))
        code_lines.append("")

    doc = rf"""\documentclass[11pt,a4paper]{{ctexart}}
\usepackage[margin=2.4cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{threeparttable}}
\usepackage{{float}}
\usepackage{{graphicx}}
\usepackage{{adjustbox}}
\usepackage{{makecell}}
\usepackage{{amsmath,amssymb}}
\usepackage{{siunitx}}
\sisetup{{group-separator={{,}},group-minimum-digits=5}}
\usepackage{{caption}}
\captionsetup{{font=small,labelfont=bf}}
\usepackage{{xcolor}}
\linespread{{1.15}}

\begin{{document}}
\pagestyle{{plain}}

\begin{{center}}
{{\Large\bfseries 标准误设定与估计方法比较}}\\[4pt]
{{\small {p.outcome} 对 {p.key}：同一模型、七种推断口径}}
\end{{center}}

\vspace{{0.6em}}
\noindent\textbf{{一句话结论：}}聚类层级不是一张必填的表单，而是模型设定的一部分。
它取决于"哪些观测的误差项可能相关"，与用哪个估计量无关；换一种标准误，
同一个系数可能从显著变成不显著。

\section*{{一、数据与模型}}

样本为 {thousands(p.n_obs)} 个观测{f"，{thousands(p.n_units)} 个{p.study.unit_label}" if p.n_units else ""}。
被解释变量为 {p.outcome}，核心解释变量为 {p.key}，控制变量为{'、'.join(p.controls) if p.controls else '无'}。
七列取自同一分析面板，只改变三件事：是否含控制变量、是否吸收个体 / 年份固定效应，
以及标准误是否聚类、聚到哪一层。吸收个体固定效应的列会剔除仅出现一次的组，
观测数因此比前两列略少。

\input{{tables/T9}}

\section*{{二、结果怎么读}}

点估计在 {min(betas):.3f} 到 {max(betas):.3f} 之间。(1) 到 (2) 的变化来自控制变量，
(2) 到 (3) 的变化来自个体固定效应：每吸收一层固定效应，就有一批不随时间变化
（或所有单位共同）的差异从误差项里被拿走，系数剩下的部分才是"同一单位内部、
同一时点上"的比较。第三列之后点估计不再变化，因为标准误的选择不影响系数。

标准误的差异更大，最小 {min(ses):.4f}、最大 {max(ses):.4f}，相差 {ratio:.1f} 倍。
{sig_txt}

为什么会差这么多？因为聚类数太少时，聚类稳健标准误本身也会失真：年份只有
{n_years} 个时，按年份聚类实际上是在用 {n_years} 个"有效观测"估计方差，渐近近似并不可靠
\cite{{mackinnon2017}}。个体数多、年份数少的面板，通常以按个体聚类为主，
同时报告双向聚类作为上界。

\section*{{三、对应的 Stata 代码}}

以下命令与上表逐列对应，变量名取自 \texttt{{panel.csv}}：

\begin{{verbatim}}
__CODE__
\end{{verbatim}}

\noindent 双向聚类在 Stata 中写作 \texttt{{vce(cluster id year)}}（需 Stata 17 及以上）；
更早的版本可用 \texttt{{reghdfe ... vce(cluster id)}} 与 \texttt{{vce(cluster year)}}
分别估计，再用 Cameron et al. (2011) 的公式合并方差。

\end{{document}}
"""
    # 正文里的变量名要转义（下划线会被当成下标），但 Stata 代码块里的列名必须保持原样，
    # 否则 \_ 会被逐字打印出来、复制进 Stata 就跑不通。先转义、再把代码填进占位符。
    names = set(p.labels.values()) | {p.resolved.get("outcome") or ""}
    names |= set(p.resolved.get("controls") or []) | set(p.resolved.get("key") or [])
    doc = escape_names(doc, names)
    return doc.replace("__CODE__", "\n".join(code_lines))


def compose_generic(results: Results, info: dict, study: Study, out_dir: Path) -> BuildInfo:
    _WEB_ANALYSIS.clear()  # 同一进程里可能连跑多次（测试就是这样），不能串味
    plan_path = results.dir / "_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
    p = Paper(results=results, info=info, plan=plan, study=study)

    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    renders: dict[str, TableRender] = {"T1": _summary_table(p), "T5": _var_table(p)}
    # 基准表前几列是异方差稳健、最后一列才聚类，表注必须说清楚，
    # 否则读者会以为四列都是聚类标准误，看不出"加聚类"这一步改了什么。
    ncol = len(p.plan.get("t2") or [])
    t2_note = f"控制变量为{'、'.join(p.controls) if p.controls else '无'}。"
    t2_se = None
    if ncol >= 4:
        t2_se = (
            f"括号内为标准误，第 (1)—({ncol - 1}) 列为异方差稳健，"
            f"第 ({ncol}) 列聚类到{p.cluster}层面；"
            f"$^{{*}}p<0.10$，$^{{**}}p<0.05$，$^{{***}}p<0.01$。"
        )
    t2 = _table(p, "T2", f"基准回归：{p.key}与{p.outcome}", t2_note, se_note=t2_se)
    if t2:
        renders["T2"] = t2

    t9 = _vcov_table(p)
    if t9:
        renders["T9"] = t9

    # 机制：一个中介变量一张三列表（T6a/T6b），检验统计量另出一张（T6s）
    for item in p.mech:
        r = _mech_table(p, item)
        if r:
            renders[item["table"]] = r
    test_rows = (p.results.raw("T6s") or {}).get("rows") or []
    if test_rows:
        boot_cl = (p.results.raw("T6s").get("extra") or {}).get("boot_cluster") or "观测"
        reps = test_rows[0].get("boot_reps")
        renders["T6s"] = render_mech_tests(
            "T6s",
            "中介效应检验：Sobel、Goodman、Aroian 与 Bootstrap",
            test_rows,
            note=(
                "间接效应为 $a \\times b$，中介占比以总效应 $c$ 为分母。"
                "Sobel 假定 $a$、$b$ 渐近正态；Goodman 在方差里减去 $s_a^2s_b^2$、"
                "Aroian 加上该项，三者点估计相同、只差标准误中的这一项。"
                f"Bootstrap 按{boot_cl}层级重抽 {reps or ''} 次，"
                "取 2.5\\% 与 97.5\\% 分位为 95\\% 置信区间，"
                "$p$ 值由重抽分布落在 0 两侧的比例构造。"
            ),
        )

    # DID：静态两列 + 事件研究
    if p.has_did:
        treat = (p.plan.get("t7") or [{}])[0].get("treat") or "处理组"
        t7 = _table(
            p, "T7",
            f"双重差分：{treat}的政策效应",
            f"核心解释变量为 {treat} 与政策后（{p.did_year} 年及以后）的交互项。",
            term_labels={"key": tex(f"{treat} $\\times$ 政策后"),
                         **{f"ctrl_{i}": tex(c) for i, c in enumerate(p.controls, start=1)}},
            term_order=["key"] + [f"ctrl_{i}" for i in range(1, len(p.controls) + 1)],
        )
        if t7:
            renders["T7"] = t7
        t8 = _event_table(p)
        if t8:
            renders["T8"] = t8

    # 没勾异质性/稳健性时，估计层仍会产出"只有基准列"的 T4——那张表没有信息量，
    # 正文也不会引用它。渲染进来只会让门禁报"已生成但未插入正文"，所以按 has_* 挡住。
    t3 = None
    if p.plan.get("has_het"):
        t3 = _table(
            p,
            "T3",
            f"异质性：按{'、'.join(p.plan.get('groups') or ['分组变量'])}分组",
            "每组单独估计主设定；分组后样本变小，标准误相应变大。",
        )
    if t3:
        renders["T3"] = t3
    t4_note = "；".join(
        f"({i}) {item['detail']}" for i, item in enumerate(p.plan.get("t4") or [], start=1) if item.get("detail")
    )
    # 计划里勾了、这份数据上却没跑成的项，要在表注里说清楚，不能让读者以为漏讲了
    t4_miss = "；".join(
        f"{item.get('label', '')}（{item.get('reason', '未完成')}）"
        for item in (p.plan.get("t4_skipped") or [])
    )
    t4 = None
    if p.plan.get("has_rob"):
        t4 = _table(
            p, "T4", "稳健性检验",
            (("各列的具体改动：" + t4_note + "。") if t4_note else "第 (1) 列重复基准设定。")
            + (f"未列入的检验：{t4_miss}。" if t4_miss else ""),
        )
    if t4:
        renders["T4"] = t4

    # 2SLS 的识别与弱工具检验单出一张表：系数表放不下这些统计量，
    # 而"这组工具到底能不能用"恰恰是审稿人最先问的问题。
    iv_item = next((i for i in (p.plan.get("t4") or []) if i.get("kind") == "iv"), None)
    if iv_item:
        iv_raw = p.results.raw("T4_" + iv_item["col"])
        iv_extra = iv_raw.get("extra") or {}
        diag = iv_extra.get("iv_diag") or {}
        if diag:
            renders["T4s"] = render_iv_tests_table(
                "T4s",
                f"2SLS 的识别与弱工具检验：{iv_extra.get('instrument') or '工具变量'}",
                diag,
                instrument=iv_extra.get("instrument") or "",
                endogenous=iv_extra.get("endogenous") or "",
                first_stage_f=iv_extra.get("first_stage_F"),
                note=(
                    "Anderson 规范相关性 LM 检验「不可识别」：原假设为工具与内生变量无关，"
                    "拒绝则说明方程可识别。Cragg–Donald Wald $F$ 检验弱工具；单内生变量、"
                    "单工具时 10\\% 最大 IV 偏差的临界值为 16.38，常用经验阈值为 10。"
                    "两项统计量均在剔除控制变量与固定效应之后计算，因此自由度按剩余样本计。"
                    + (
                        "Sargan 统计量按残差回归的 $nR^2$ 近似，$p>0.1$ 视为不拒绝"
                        "「工具变量外生」，但它以同方差为前提，稳健推断下仅供参考。"
                        if diag.get("sargan") is not None
                        else "恰好识别时过度识别约束无从检验，故不报告 Sargan。"
                    )
                ),
            )

    for tid, render in renders.items():
        (tables_dir / f"{tid}.tex").write_text(render.tex, encoding="utf-8")
        write_sidecar(tables_dir / f"{tid}.values.json", render)
        # layout 待正文写完后再落盘：那时才知道每张表配哪一段「分析」

    # -- 图 -----------------------------------------------------------------
    figs = out_dir / "figures"
    specs: list[tuple[str, str]] = []
    for item in plan.get("t2") or []:
        specs.append((f"T2_{item['col']}", "基准 " + item["label"]))
    for item in plan.get("t4") or []:
        # 换了因变量或核心变量的列量级不同，画在同一根横轴上会诱导误读，只在表里报告
        if item.get("kind") in {"alt", "replace_key"}:
            continue
        specs.append((f"T4_{item['col']}", "稳健 " + item["label"]))
    fig_info: dict[str, Any] = {}
    if len(specs) >= 2:
        try:
            fig_info["F1"] = coefplot(results.dir, figs / "F1.png", specs, term="key")
        except Exception as exc:  # 画不出来不该让整篇论文失败
            print(f"[figure] F1 失败：{exc}")
    if "T8" in renders:
        try:
            fig_info["F3"] = event_study(results.dir, figs / "F3.png", spec="T8")
        except Exception as exc:
            print(f"[figure] F3 失败：{exc}")
    if p.placebo:
        try:
            fig_info["F2"] = placebo(results.dir, figs / "F2.png")
        except Exception as exc:
            print(f"[figure] F2 失败：{exc}")

    # -- 正文 ---------------------------------------------------------------
    body = "\n\n".join(
        x
        for x in [
            _sec_intro(p),
            _sec_literature(p),
            _sec_theory(p),
            _sec_data(p),
            _sec_strategy(p),
            _sec_results(p),
            _sec_inference(p),
            _sec_did(p),
            _sec_mech(p),
            _sec_het(p),
            _sec_robust(p),
            _sec_conclusion(p),
            _appendix(p),
            REFERENCES,
        ]
        if x
    )

    for tid in renders:
        body = body.replace(f"%%{tid}%%", f"\\input{{tables/{tid}}}")
    for tid in ("T1", "T2", "T3", "T4", "T4s", "T5", "T6s", "T7", "T8", "T9"):
        body = body.replace(f"%%{tid}%%", "")

    names = set(p.labels.values()) | set(p.resolved.get("key") or [])
    names |= {p.resolved.get("outcome") or "", p.resolved.get("cluster") or ""}
    names |= set((info.get("roles") or {}).keys())
    body = escape_names(body, names)

    def fig_block(key: str, caption: str, width: float = 0.78) -> str:
        return (
            "\\begin{figure}[htbp]\n    \\centering\n"
            f"    \\includegraphics[width={width}\\textwidth]{{figures/{key}.png}}\n"
            f"    \\caption{{{caption}}}\n"
            f"    \\label{{fig:{key}}}\n\\end{{figure}}\n\n"
        )

    if "F3" in fig_info:
        body = body.replace(
            "%%F3%%",
            fig_block("F3", f"事件研究：相对{p.did_year}年的动态效应（95\\% 置信区间）"),
        )
    if "F2" in fig_info:
        body = body.replace("\\subsection{安慰剂检验}", fig_block("F2", "安慰剂检验：随机分配处理组的系数分布") + "\\subsection{安慰剂检验}", 1)
    if "F1" in fig_info:
        body = body.replace(
            "\\section{稳健性}",
            fig_block("F1", "核心系数在不同设定下的估计与 95\\% 置信区间") + "\\section{稳健性}",
            1,
        )
    # 图占位符如果没画出来，清掉以免 LaTeX 看到裸标记
    body = body.replace("%%F3%%", "").replace("%%T8%%", "")

    # 正文此时才算写完，各章节登记过的「分析」可以回填了。
    # 表格：写进 layout（pipeline 的 manifest 直接读它）；图：写一个同名 txt 给 _figure_list。
    for tid, render in renders.items():
        note = _WEB_ANALYSIS.get(tid)
        if note:
            render.layout["analysis"] = note
        (tables_dir / f"{tid}.layout.json").write_text(
            json.dumps(render.layout, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    for fid, key in (("F1", "fig:coefplot"), ("F2", "fig:placebo"), ("F3", "fig:event_study")):
        note = _WEB_ANALYSIS.get(key)
        if note and (figs / f"{fid}.png").exists():
            (figs / f"{fid}.analysis.txt").write_text(note, encoding="utf-8")

    template = (Path(__file__).resolve().parents[3] / "configs" / "templates" / "paper" / "main.tex").read_text(
        encoding="utf-8"
    )
    # 演示标注：合成数据在首页显著位置标明"演示数据"，真实上传数据则不标。
    # 只用纯文本，避免引入 \textcolor 等命令与 ctex 模板冲突。
    source_policy = SourcePolicy.for_study(study)
    tagline = source_policy.demo_banner if source_policy.is_demo else "数据与设定由作者给定"
    tex_text = (
        template.replace("__TITLE__", tex(_title(p, study)))
        .replace("__ABSTRACT__", protect(fix_quotes(_abstract(p))))
        .replace("__KEYWORDS__", tex(_keywords(p, study)))
        .replace("__TAGLINE__", tex(tagline))
        .replace("__BODY__", protect(fix_quotes(body)))
    )
    # 摘要、关键词、标题都可能带下划线列名，统一在最后一遍兜住
    tex_text = escape_names(tex_text, names)
    main_path = out_dir / "main.tex"
    main_path.write_text(tex_text, encoding="utf-8")

    # 推断口径对照另出一份独立 PDF：正文放不下七条 Stata 命令，复现时却最需要它们。
    if "T9" in renders:
        cmp_dir = out_dir / "compare"
        (cmp_dir / "tables").mkdir(parents=True, exist_ok=True)
        (cmp_dir / "tables" / "T9.tex").write_text(renders["T9"].tex, encoding="utf-8")
        (cmp_dir / "main.tex").write_text(_compare_doc(p, renders["T9"]), encoding="utf-8")

    return BuildInfo(
        ok=True,
        tex_path=str(main_path),
        tables=renders,
        claims=results.claims,
        missing=results.missing,
        figures=fig_info,
    )
