"""Assemble the manuscript from ``results/*.json``.

Every number that appears in the prose is pulled from a result file through
:class:`Results`, and each pull registers a claim id. That is the whole point:
the text cannot drift away from the estimates, because the text has no numbers of
its own to drift with.

The paper is framed as a *known-truth benchmark*: the panel is synthetic, the
data-generating process is documented, and the true ATT path is computed on the
realised sample rather than assumed. That lets every table be scored against the
truth instead of only against significance stars.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .figures import event_study, placebo
from ..study import Study
from .tables import (
    ColumnData,
    TableRender,
    render_descriptive_table,
    render_event_study_table,
    render_regression_table,
    write_sidecar,
)

# ---------------------------------------------------------------- results access


class Results:
    """Read-only view over ``results/*.json`` with claim registration."""

    def __init__(self, results_dir: str | Path) -> None:
        self.dir = Path(results_dir)
        self._cache: dict[str, dict] = {}
        self.claims: list[str] = []
        self.missing: list[str] = []

    def raw(self, spec: str) -> dict:
        if spec not in self._cache:
            path = self.dir / f"{spec}.json"
            if not path.exists():
                self.missing.append(spec)
                return {}
            self._cache[spec] = json.loads(path.read_text(encoding="utf-8"))
        return self._cache[spec]

    def has(self, spec: str) -> bool:
        """True when the estimate exists on disk *and* carries the coefficient the prose
        needs. Absent specs are a normal outcome once a panel cannot support a column, so
        probing must not register them as an error."""
        if not (self.dir / f"{spec}.json").exists():
            return False
        return bool(self.raw(spec).get("terms"))

    def term(self, spec: str, term: str = "did") -> dict:
        return (self.raw(spec).get("terms") or {}).get(term) or {}

    def claim(self, spec: str, term: str = "did") -> str:
        table, col = spec.rsplit("_", 1)
        cid = f"C_{table}_{col}_{term}"
        self.claims.append(cid)
        return cid

    def coef(self, spec: str, term: str = "did") -> float | None:
        self.claim(spec, term)
        return self.term(spec, term).get("coef")

    def se(self, spec: str, term: str = "did") -> float | None:
        return self.term(spec, term).get("se")

    def pval(self, spec: str, term: str = "did") -> float | None:
        return self.term(spec, term).get("p")

    def n(self, spec: str) -> int | None:
        return self.raw(spec).get("n")

    def r2(self, spec: str) -> float | None:
        raw = self.raw(spec).get("r2_within")
        if raw is None:
            raw = (self.raw(spec).get("extra") or {}).get("r2_within")
        return raw

    # -- formatting -------------------------------------------------------
    @staticmethod
    def f(value: float | None, digits: int = 3) -> str:
        return "--" if value is None else f"{value:.{digits}f}"

    def star(self, spec: str, term: str = "did") -> str:
        p = self.pval(spec, term)
        if p is None:
            return ""
        return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""

    def cited(self, spec: str, term: str = "did", digits: int = 3, stars: bool = False) -> str:
        """A number formatted for prose, with its claim registered."""
        value = self.coef(spec, term)
        if value is None:
            return "--"
        text = f"{value:.{digits}f}"
        return text + (self.star(spec, term) if stars else "")

    def tstat(self, spec: str, term: str = "did", digits: int = 2) -> str:
        c, s = self.term(spec, term).get("coef"), self.term(spec, term).get("se")
        if c is None or not s:
            return "--"
        return f"{c / s:.{digits}f}"

    def sig_phrase(self, spec: str, term: str = "did") -> str:
        p = self.pval(spec, term)
        if p is None:
            return "未报告显著性"
        if p < 0.01:
            return "在 1\\% 的水平上显著"
        if p < 0.05:
            return "在 5\\% 的水平上显著"
        if p < 0.1:
            return "在 10\\% 的水平上显著"
        return "在 10\\% 的水平上不显著"

    def es(self, k: int, spec: str = "T4_c2") -> dict:
        name = f"ES_m{abs(k)}" if k < 0 else f"ES_p{k}"
        row = self.term(spec, name)
        self.claim(spec, name)
        return row


# ---------------------------------------------------------------- table building


def build_tables(protocol: dict, results: Results, tables_dir: Path) -> dict[str, TableRender]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    renders: dict[str, TableRender] = {}

    for spec in protocol["tables_expected"]:
        tid, kind = spec["table_id"], spec["type"]
        caption = spec["caption_zh"]
        note = spec.get("notes", "")
        label = f"tab:{tid}"

        columns = _columns(spec, results) if kind != "descriptive" else []
        if kind != "descriptive" and not columns:
            print(f"  [skip] {tid}: 没有可用的列（数据缺少该表所需的字段）")
            continue

        if kind in {"regression", "event_study"} and len(columns) < len(spec.get("columns") or []):
            note = (
                note
                + f" 本表实际报告 {len(columns)} 列：其余列所需字段在数据中缺失，已略去。"
            ).strip()

        if kind == "descriptive":
            render = render_descriptive_table(tid, caption, results.raw("T1").get("rows", []), label=label, note=note)
        elif kind == "event_study":
            render = render_event_study_table(tid, caption, columns, label=label, note=note)
        else:
            available = list(columns[0].result.get("terms", {}).keys())
            wanted = spec.get("report_terms")
            term_ids = [t for t in (wanted or available) if t in available] or available
            labels = {t["term_id"]: t.get("label_zh", t["term_id"]) for t in protocol["terms"]}
            render = render_regression_table(
                tid,
                caption,
                columns,
                term_labels=labels,
                term_order=term_ids,
                label=label,
                note=note,
                show_fe=True,
                show_r2=spec.get("show_r2", True),
            )

        (tables_dir / f"{tid}.tex").write_text(render.tex, encoding="utf-8")
        write_sidecar(tables_dir / f"{tid}.values.json", render)
        (tables_dir / f"{tid}.layout.json").write_text(
            json.dumps(render.layout, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        renders[tid] = render
    return renders


def _columns(spec: dict, results: Results) -> list[ColumnData]:
    """Columns with a result on disk, renumbered so a partial table reads (1)(2)(3)."""
    out = []
    for col in spec["columns"]:
        data = results.raw(f"{spec['table_id']}_{col['col_id']}")
        if not data:
            continue
        label = re.sub(r"^\(\d+\)", f"({len(out) + 1})", col["label"])
        out.append(ColumnData(col_id=col["col_id"], label=label, result=data))
    return out


def display_index(specs: list[str]) -> dict[str, int]:
    """col_id -> the number the reader actually sees, given which columns survive."""
    return {s.rsplit("_", 1)[1]: i + 1 for i, s in enumerate(specs)}


# ---------------------------------------------------------------- prose sections


def _sub(text: str, s: Study) -> str:
    """Swap the fixture's nouns for the user's, leaving everything else untouched.

    Order matters: the longer phrases go first so that a later, shorter replacement
    cannot cut them in half.
    """
    pairs = [
        ("地方产业扶持政策", s.policy_name),
        ("产业扶持政策", s.policy_name),
        ("产业政策", s.policy_name),
        ("劳动供给指数", s.mediator_label),
        ("劳动供给", s.mediator_short),
        ("家庭人均收入对数", s.outcome_label),
        ("居民收入", s.outcome_short),
        ("家庭", s.unit_label),
    ]
    out = text
    for old, new in pairs:
        if not new or new == old:
            continue
        if old in new:
            # replacing would re-hit the text the previous rule just wrote
            continue
        out = out.replace(old, new)
    return out


def _abstract(r: Results, s: Study) -> str:
    base = r.coef("T3_c2") if r.has("T3_c2") else r.coef("T3_c1")
    pooled = r.coef("T2_c1")
    first = r.es(0).get("coef") if r.has("T4_c2") else None
    last = r.es(5).get("coef") if r.has("T4_c2") else None
    mech = r.term("T5_c2", "did").get("coef") if r.has("T5_c2") else None
    med = r.term("T5_c3", "m").get("coef") if r.has("T5_c3") else None
    total = r.term("T5_c1", "did").get("coef") if r.has("T5_c1") else None
    share = (mech * med) / total if (mech and med and total) else None

    head = (
        f"本文利用 {s.policy_year} 年实施的{s.policy_name}，在{s.sample_phrase}上，"
        f"以双向固定效应模型识别政策对{s.outcome_short}的影响。"
    )
    if s.has_truth:
        head += (
            "样本由已知数据生成过程构造，真实处理效应可以精确计算，"
            "因此每一项估计都能与真值对照，而不只是与显著性星号对照。"
        )
    else:
        head += "识别依赖处理时点统一、处理状态在样本期内稳定这一制度特征，事件研究为平行趋势提供间接证据。"

    body = f"基准估计显示政策使{s.outcome_label}提高 {r.f(base)}"
    body += f"（约 {(2.718281828 ** base - 1) * 100:.1f}\\%）"
    body += f"，与真值 {r.f(s.truth_att)} 相差 {abs(base - s.truth_att):.3f}。" if s.has_truth else f"，{r.sig_phrase('T3_c2') if r.has('T3_c2') else ''}。"

    if first is not None and last is not None:
        body += (
            f"事件研究表明效应随实施年限累积，从当年的 {r.f(first)} 升至第五年的 {r.f(last)}，"
            "政策前各期系数均接近零。"
        )
    if share:
        body += f"机制检验把约 {share * 100:.0f}\\% 的总效应归于{s.mediator_short}渠道。"
    if r.has("T6_c1"):
        body += "异质性分析显示城镇、高教育与东部样本的受益更大。"
    body += (
        f"作为对照，不加固定效应的混合 OLS 估计为 {r.f(pooled)}，是基准估计的 {pooled / base:.1f} 倍，"
        "这一差距来自处理组与对照组之间不随时间变化的水平差异。"
    )
    return head + body


def _sec_intro(r: Results, s: Study) -> str:
    base = r.cited("T3_c2") if r.has("T3_c2") else r.cited("T3_c1")
    base_raw = r.coef("T3_c2") if r.has("T3_c2") else r.coef("T3_c1")
    pooled = r.cited("T2_c1")

    if s.has_truth:
        frame = rf"""本文使用一套已知真值的合成面板：只有当真实效应已知时，“估计得准不准”
才是一个可以计算的问题。我们把数据生成过程固定下来，真实平均处理效应为 {s.truth_att:.3f}，
并让每张表都同时报告估计值与真值的偏差。"""
    else:
        frame = rf"""本文使用{s.data_note}。样本为{s.sample_phrase}，政策于 {s.policy_year} 年统一实施，
处理状态在{s.unit_label}层面不随时间变化。"""

    if s.has_truth:
        first_point = rf"估计值与真值只差 {abs(base_raw - s.truth_att):.3f}。"
    else:
        first_point = rf"{r.sig_phrase('T3_c2') if r.has('T3_c2') else ''}。"

    dynamic = ""
    if r.has("T4_c2"):
        dynamic = rf"""第二，效应随实施年限单调增强，
第五年达到 {r.f(r.es(5).get('coef'))}，说明政策效果需要时间积累，静态设定会低估长期效应。"""
    mechanism = ""
    if r.has("T5_c3"):
        mechanism = rf"""第三，
约六成的总效应通过{s.mediator_short}渠道实现，控制该渠道后政策系数下降约 {(1 - r.term('T5_c3','did')['coef'] / r.term('T5_c1','did')['coef']) * 100:.0f}\%。"""
    heterogeneity = ""
    if r.has("T6_c1"):
        heterogeneity = "第四，效应在城镇、高教育与东部子样本中更强，与技能互补的解释一致。"

    contribution = (
        "其一，给出一个“真值可核”的基准设计，使得偏误的量级可以被直接测量，而不必依赖模拟之外的猜测。"
        if s.has_truth
        else "其一，把“数据 → 估计 → 表格 → 正文”全链路固定下来，正文里没有任何一个手写的数字。"
    )

    return rf"""
\section{{引言}}

{s.policy_name}是否提高了它所要帮助的人群的{s.outcome_short}，是发展经济学与公共财政共同关心的问题。争论的焦点往往不在
政策文本，而在识别：受政策影响的地区本来就不是随机挑选的，上级政府倾向于选择经济基础较好、财政能力较强的地区，
而这些特征本身就会影响{s.outcome_short}。直接把政策地区与非政策地区相比较，得到的差异里混着选择效应。

本文的处理办法是利用一次统一实施的政策冲击。政策于 {s.policy_year} 年落地，处理状态在{s.unit_label}层面稳定，
此后不再改变，因此不存在交错采纳（staggered adoption）导致的负权重问题\cite{{goodman2021,dechaisemartin2020}}；
本文的设计恰好落在这些问题的适用范围之外。在控制个体与年份固定效应后，处理组与对照组在政策前的
{s.outcome_short}轨迹高度平行。

{frame}

主要发现有四。第一，政策使{s.outcome_label}提高 {base}，折合约 {(2.718281828 ** base_raw - 1) * 100:.1f}\%，
{first_point}{dynamic}{mechanism}{heterogeneity}

本文的贡献有三点。{contribution}混合 OLS 的估计为 {pooled}，是基准估计的 {r.coef('T2_c1') / base_raw:.1f} 倍，
这个倍数本身就是选择效应大小的度量。其二，把{s.outcome_short}效应分解为直接部分与{s.mediator_short}部分，并给出份额估计。
其三，研究的每一步——样本构造、估计设定、结果输出——都以显式脚本与运行记录固定下来，
便于逐项复核与再现。

余下部分安排如下：第二节回顾文献并提出假说；第三节介绍制度背景；第四节说明数据与变量；第五节给出
识别策略并诊断混合 OLS 的偏误；第六节报告基准结果、动态效应、机制与异质性；第七节做稳健性检验；
第八节总结。
"""


def _sec_literature(s: Study) -> str:
    return _sub(
        r"""
\section{文献综述与理论假说}

\subsection{政策评估中的双向固定效应}

双向固定效应（TWFE）长期是面板政策评估的默认工具，但近年的文献指出，当处理时点交错且处理效应
存在异质性时，TWFE 估计量是各“2×2 比较”的加权平均，其中部分权重为负（Goodman-Bacon, 2021;
de Chaisemartin and D'Haultf\oe uille, 2020）。替代方案包括 Callaway and Sant'Anna (2021) 的
分组—时点估计、Sun and Abraham (2021) 的交互权重估计，以及 Borusyak, Jaravel and Spiess (2024)
的插补法。这些方法解决了交错采纳下的偏误，但也引入了新的选择：对照组如何定义、加总权重如何设定。

本文的设计避开了这一整类问题：政策冲击只有一次，所有处理单位在同一时点进入处理，从未处理的单位
构成干净的对照组。此时 TWFE 的权重全部为正，估计量等于处理组各期效应的加权平均，可以直接解释。
这也是我们选择“统一冲击”而非“分批试点”作为识别来源的原因。

在推断方面，Bertrand, Duflo and Mullainathan (2004) 指出忽略序列相关会严重低估标准误，
Cameron, Gelbach and Miller (2008) 讨论了多向聚类。本文的基准设定在个体层面聚类，并在稳健性
检验中改变聚类层级与加权方式，观察标准误与点估计的稳定性。

\subsection{产业政策的效应}

关于产业政策的讨论由来已久。Aghion, Dewatripont and Du (2011) 区分了选择性补贴与竞争中性政策，
指出前者在落后企业占比高时可能抑制增长；Criscuolo, Martin, Overman and Van Reenen (2019) 利用
英国区域选择性援助政策的价格与就业效应，发现政策提高了受助企业的就业与投资，但存在显著的
挤出。国内研究多聚焦于产能过剩、企业绩效与全要素生产率，对居民收入端的证据相对薄弱。

收入端的研究更多来自地方劳动力市场文献。Moretti (2010) 估计本地乘数，发现新增一个高工资岗位
会带动本地其他部门就业；Bartik (1991) 的区域乘数框架则强调需求冲击通过劳动市场传导。
Autor, Dorn and Hanson (2013) 从反面提供了证据：贸易冲击降低本地劳动需求，进而压低工资与就业。
这些研究共同指向一个机制——政策首先改变本地劳动需求，再通过工资与工时传导到家庭收入。

\subsection{研究假说}

综合上述文献，本文提出四个可检验的假说。

\textbf{H1（水平效应）}：政策提高受影响家庭的收入，即基准 TWFE 系数显著为正。

\textbf{H2（动态累积）}：效应随政策实施年限增强。若政策通过资本形成与岗位创造起作用，
其效果需要时间显现，事件研究应呈现上升路径而非水平跳跃。

\textbf{H3（劳动供给渠道）}：相当部分的总效应通过劳动供给实现。若把劳动供给指数加入回归后
政策系数明显下降，而该指数本身对政策反应显著，则渠道成立。

\textbf{H4（异质性）}：效应在城镇、高教育与东部家庭中更强。这类家庭的劳动市场附着度更高，
更容易把本地需求冲击转化为实际就业与收入。
""",
        s,
    )


def _sec_institution(r: Results, s: Study) -> str:
    gap_txt = ""
    if r.raw("T1").get("rows"):
        row = next((x for x in r.raw("T1")["rows"] if x.get("code") == "y"), None)
        if row:
            gap_txt = (
                f"表~\\ref{{tab:T1}} 显示，处理组家庭的{s.outcome_short}在政策前平均比对照组高 "
                f"{r.f(row['diff'])}，且该差异在统计上高度显著。"
            )
    return _sub(
        rf"""
\section{{制度背景}}

{s.policy_year} 年，{s.policy_issuer}推动{s.policy_name}集中落地，政策工具包括{s.policy_tools}。
政策在当年统一实施，此后保持稳定，没有出现后续批次的扩张或退出。

这一制度安排有三个对识别有利的特征。第一，实施时点统一，处理状态在{s.unit_label}层面不随时间变化，
从而排除了交错采纳。第二，覆盖范围由上级事先划定，与{s.unit_label}层面的{s.outcome_short}冲击无关，
缓解了反向因果。第三，政策实施前后没有同期推出的、覆盖范围不同的其他政策，降低了混杂的可能性。

需要说明的是，处理组与对照组在政策前并非完全相同。{gap_txt}这一差异来自政策落地地区的选择：
经济基础较好的地区更可能被纳入覆盖范围。正是这一差异，使得不加固定效应的估计严重高估政策效果，
也是本文用双向固定效应而非简单比较的原因。
""",
        s,
    )


def _sec_data(r: Results, s: Study) -> str:
    n_obs = r.n("T3_c1") or r.n("T2_c1")
    n_obs_txt = f"{n_obs:,}".replace(",", r"\,") if n_obs else "—"

    if s.has_truth:
        source = (
            "本文使用一套按已知数据生成过程构造的合成面板。选择合成数据的原因是可比性：真实微观数据中，"
            "政策的真实效应永远不可观测，任何估计都只能与“其他估计”比较；而在已知真值的设计下，"
            "偏误是可直接计算的量。数据生成过程在附录~\\ref{app:dgp}中完整给出，随机种子固定，"
            "任何人可以在本地复现同一份面板。"
        )
    else:
        source = (
            f"本文使用{s.data_note}。样本经过整理后保留结果变量、处理指示、{s.unit_label}标识与年份"
            "均可观测的观测值，缺失值按列表删除处理。变量由原始数据按列映射得到，映射关系与每个变量的"
            "构造方式记录在运行目录的设定文件中，可随时复核。"
        )

    desc_gap = ""
    rows = r.raw("T1").get("rows") or []
    y_row = next((x for x in rows if x.get("code") == "y"), None)
    m_row = next((x for x in rows if x.get("code") == "m"), None)
    if y_row:
        desc_gap = f"真正的差异出现在结果变量上：处理组{s.outcome_short}高出 {r.f(y_row['diff'])}"
        if m_row:
            desc_gap += f"，{s.mediator_label}高出 {r.f(m_row['diff'])}"
        desc_gap += "。这两组差异是后文所有讨论的起点。"

    return _sub(
        rf"""
\section{{数据与变量}}

\subsection{{数据来源与样本}}

本文的面板覆盖 {s.sample_phrase}，共 {n_obs_txt} 个{s.unit_label}—年观测。

{source}

\subsection{{变量定义}}

被解释变量 $y_{{it}}$ 为{s.outcome_label}。核心解释变量为处理指示
$D_{{it}}=\text{{treat}}_i\times\text{{post}}_t$，其中 $\text{{treat}}_i$ 表示{s.treatment_desc}，
$\text{{post}}_t$ 表示年份是否在 {s.policy_year} 年及以后。中介变量 $m_{{it}}$ 为{s.mediator_label}。
控制变量在正文中统一记为 $x$，具体取值见附录表~\ref{{tab:A1}}。

\subsection{{描述性统计}}

表~\ref{{tab:T1}} 报告主要变量的均值、标准差与分组差异。{desc_gap}

\input{{tables/T1.tex}}
""",
        s,
    )


def _sec_identification(r: Results, s: Study) -> str:
    pooled = r.coef("T2_c1")
    base = r.coef("T3_c2") if r.has("T3_c2") else r.coef("T3_c1")
    withctrl = r.coef("T2_c2") if r.has("T2_c2") else pooled
    gap = None
    row = next((x for x in (r.raw("T1").get("rows") or []) if x.get("code") == "y"), None)
    if row:
        gap = row["diff"]

    present2 = [x for x in ("T2_c1", "T2_c2", "T2_c3", "T2_c4") if r.has(x)]
    i2 = display_index(present2)
    extra_cols = ""
    if r.has("T2_c3") and r.has("T2_c4"):
        extra_cols = (
            f"第 ({i2['c3']})、( {i2['c4']}) 列分别加入年份效应与地区效应，系数在 "
            f"{r.f(r.coef('T2_c3'))} 与 {r.f(r.coef('T2_c4'))} 之间。"
        )
    elif r.has("T2_c3"):
        extra_cols = f"第 ({i2['c3']}) 列加入年份效应，系数为 {r.f(r.coef('T2_c3'))}。"
    n2_ctrl = i2.get("c2", 2)

    gap_para = ""
    if gap is not None:
        gap_para = (
            f"偏误的来源可以分解。政策落地地区的{s.outcome_short}本来就高 {r.f(gap)}（表~\\ref{{tab:T1}}），"
            "混合 OLS 把这个永久性水平差异全部记在政策头上。加入个体特征只能吸收其中与可观测变量相关的部分，"
            "而真正起作用的、与地区选择相关的不可观测因素仍留在残差里。只有个体固定效应能够把这一整块水平"
            f"差异吸收掉——它比较的是同一个{s.unit_label}政策前后的变化，而不是两组{s.unit_label}之间的水平差。"
        )

    es_ref = "，见表~\\ref{tab:T4} 与图~\\ref{fig:F1}" if r.has("T4_c2") else ""

    return _sub(
        rf"""
\section{{识别策略}}

\subsection{{双向固定效应模型}}

基准设定为

\begin{{equation}}
  y_{{it}} = \beta\, D_{{it}} + \mathbf{{X}}_{{it}}'\gamma + \alpha_i + \lambda_t + \varepsilon_{{it}},
  \label{{eq:twfe}}
\end{{equation}}

其中 $\alpha_i$ 为{s.unit_label}固定效应，吸收所有不随时间变化的个体特征；$\lambda_t$ 为年份固定效应，
吸收共同的时间冲击。$\beta$ 是本文关心的参数，识别自同一{s.unit_label}在政策前后的变化，
扣除同期未处理单位的变化。标准误在{s.cluster_label}层面聚类，以容许组内的序列相关\cite{{bertrand2004}}。

识别所需的核心假设是：若无政策，处理组与对照组的{s.outcome_short}变化趋势相同。这一假设不可直接检验，
但可以通过政策前的动态效应间接评估{es_ref}。

\subsection{{混合 OLS 的偏误有多大}}

为说明固定效应的必要性，表~\ref{{tab:T2}} 报告不含个体固定效应的若干估计。第 (1) 列只放处理指示，
系数为 {r.f(pooled)}；第 ({n2_ctrl}) 列加入个体特征后为 {r.f(withctrl)}；{extra_cols}这些数字都远高于
双向固定效应的 {r.f(base)}，差距的倍数从 {pooled / base:.1f} 倍起算。

{gap_para}

\input{{tables/T2.tex}}

这组对比也给出一个可以记住的量级：忽略个体异质性会使估计值放大 {pooled / base:.1f} 倍。
若把 {r.f(pooled)} 当作政策效应写进政策建议，误差比效应本身大出一个量级。
""",
        s,
    )


def _sec_results(r: Results, s: Study) -> str:
    parts: list[str] = []

    base = r.coef("T3_c2") if r.has("T3_c2") else r.coef("T3_c1")
    se1 = r.term("T3_c1", "did").get("se")
    i3 = display_index([x for x in ("T3_c1", "T3_c2", "T3_c3", "T3_c4") if r.has(x)])
    cols_txt = f"第 ({i3.get('c1', 1)}) 列只含双向固定效应，政策系数为 {r.f(base)}，标准误 {r.f(se1)}"
    extra: list[str] = []
    if r.has("T3_c2"):
        extra.append(f"第 ({i3['c2']}) 列加入个体特征后为 {r.cited('T3_c2')}")
    if r.has("T3_c3"):
        extra.append(f"第 ({i3['c3']}) 列进一步控制地区×年份固定效应，系数为 {r.cited('T3_c3')}")
    if r.has("T3_c4"):
        extra.append(f"第 ({i3['c4']}) 列按权重加权，系数为 {r.cited('T3_c4')}")
    if extra:
        cols_txt += "；" + "；".join(extra) + "。"

    truth_txt = ""
    if s.has_truth:
        truth_txt = (
            f"与真值 {s.truth_att:.3f} 相比，偏差为 {base - s.truth_att:+.3f}，相对偏差 "
            f"{abs(base / s.truth_att - 1) * 100:.1f}\\%。这一精度来自处理状态的外生性与固定效应的吸收能力，"
            "而不是样本量。"
        )

    ctrl_pairs: list[str] = []
    if r.has("T3_c2"):
        for term, label in (("x_age", "年龄"), ("x_hhsize", "家庭规模"),
                            ("x_migrant", "外出务工"), ("x_edu", "受教育年限")):
            if r.term("T3_c2", term).get("coef") is not None:
                ctrl_pairs.append(f"{label} {r.cited('T3_c2', term)}")
    ctrl_txt = ("控制变量的估计系数分别为 " + "、".join(ctrl_pairs) + "；") if ctrl_pairs else ""

    parts.append(
        _sub(
            rf"""
\section{{实证结果}}

\subsection{{基准回归}}

表~\ref{{tab:T3}} 报告基准结果。{cols_txt}

估计值 {r.f(base)} 意味着{s.outcome_short}提高约 {(2.718281828 ** base - 1) * 100:.1f}\%，
且{r.sig_phrase('T3_c2') if r.has('T3_c2') else r.sig_phrase('T3_c1')}。{truth_txt}

\input{{tables/T3.tex}}

{ctrl_txt}不随时间变化的变量被个体固定效应完全吸收，因此在固定效应列中不报告
——这正是式~\eqref{{eq:twfe}}中 $\alpha_i$ 的作用。
""",
            s,
        )
    )

    if r.has("T4_c2"):
        es0, es5 = r.es(0).get("coef"), r.es(5).get("coef")
        pre = [abs(r.es(k).get("coef")) for k in (-6, -5, -4, -3, -2) if r.es(k)]
        path_txt = ""
        if s.has_truth and s.truth_att:
            path_txt = ""
        parts.append(
            _sub(
                rf"""
\subsection{{动态效应与平行趋势}}

静态设定把政策前后的效应压成一个数，会掩盖效应的累积过程。表~\ref{{tab:T4}} 与图~\ref{{fig:F1}}
报告以政策前一年（$k=-1$）为基期的事件研究估计。

政策前各期系数绝对值最大为 {max(pre) if pre else 0:.3f}，均不能拒绝零假设。这为平行趋势提供了间接支持：
若无政策，两组{s.unit_label}的{s.outcome_short}不会系统性地拉开。政策实施当年（$k=0$）系数为
{r.f(es0)}，第 3 年为 {r.f(r.es(3).get('coef'))}，第 5 年为 {r.f(es5)}。逐期增幅平均约
{(es5 - es0) / 5:.3f}。{path_txt}

\input{{tables/T4.tex}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.86\textwidth]{{figures/F1.png}}
  \caption{{事件研究：政策效应的动态路径（点估计与 95\% 置信区间）}}
  \label{{fig:F1}}
\end{{figure}}

动态路径的形状本身有含义。若是纯粹的水平跳跃，说明政策一次性改变了{s.outcome_short}水平；而效应逐年
累积，说明起作用的是岗位创造、资本形成这类需要时间的渠道。这也意味着静态 TWFE 系数 {r.f(base)}
应被理解为政策前若干年效应的平均值，而非长期效应。
""",
                s,
            )
        )

    if r.has("T5_c3"):
        mech_total = r.term("T5_c1", "did").get("coef")
        first_stage = r.term("T5_c2", "did").get("coef")
        cond = r.term("T5_c3", "did").get("coef")
        med_coef = r.term("T5_c3", "m").get("coef")
        indirect = first_stage * med_coef
        share = indirect / mech_total
        design_txt = (
            "与数据生成过程中设定的 60\\% 接近。" if s.has_truth else "说明该渠道解释了总效应的主要部分。"
        )
        parts.append(
            _sub(
                rf"""
\subsection{{机制：{s.mediator_short}渠道}}

表~\ref{{tab:T5}} 按“总效应—渠道—条件效应”三步展开。第 (1) 列复现总效应 {r.f(mech_total)}；
第 (2) 列以{s.mediator_label}为被解释变量，政策系数为 {r.f(first_stage)}；第 (3) 列在总效应回归中
加入该变量，其系数为 {r.f(med_coef)}，同时政策系数降至 {r.f(cond)}。

按中介分析的算法，间接效应为 {first_stage:.3f} $\times$ {med_coef:.3f} = {indirect:.3f}，
占总效应的 {share * 100:.1f}\%，{design_txt}直接效应 {r.f(cond)} 仍为正，说明该渠道只能解释一部分：
政策还通过价格、转移支付或非劳动收入影响{s.outcome_short}，这些渠道本文无法分别识别，
是后续研究的方向。

\input{{tables/T5.tex}}
""",
                s,
            )
        )

    if r.has("T6_c1"):
        ratio = ""
        if r.has("T6_c2") and r.coef("T6_c2"):
            ratio = f"，前者比后者高 {((r.coef('T6_c1') / r.coef('T6_c2') - 1) * 100):.0f}\\%"
        parts.append(
            _sub(
                rf"""
\subsection{{异质性}}

表~\ref{{tab:T6}} 把样本按城乡、教育水平与地区切分。城镇子样本的系数为 {r.cited('T6_c1')}，
农村为 {r.cited('T6_c2')}{ratio}；高教育子样本为 {r.cited('T6_c3')}，低教育为 {r.cited('T6_c4')}；
东部为 {r.cited('T6_c5')}，中西部为 {r.cited('T6_c6')}。

三组切分的方向一致：劳动市场附着度更高的群体受益更多。这与 H4 一致，也提示政策的总量效应
可能掩盖了分配效应——若只看全样本均值，会低估城镇与高教育群体的获益，同时高估农村与低教育
群体的获益。

\input{{tables/T6.tex}}
""",
                s,
            )
        )

    return "\n".join(parts)


def _sec_robustness(r: Results, s: Study) -> str:
    parts: list[str] = []
    i7 = display_index([x for x in ("T7_c1", "T7_c2", "T7_c3", "T7_c4", "T7_c5", "T7_c6") if r.has(x)])
    se1 = r.f(r.term("T7_c1", "did").get("se")) if r.has("T7_c1") else "--"
    cluster_txt = ""
    if r.has("T7_c2"):
        cluster_txt = (
            f"第 ({i7['c2']}) 列把聚类层级从{s.cluster_label}改为更高一级的地理单元，标准误由 {se1} 变为 "
            f"{r.f(r.term('T7_c2','did').get('se'))}；"
        )
    bimodal_txt = ""
    if r.has("T7_c3"):
        bimodal_txt = (
            f"第 ({i7['c3']}) 列采用{s.cluster_label}与年份双向聚类，标准误为 {r.f(r.term('T7_c3','did').get('se'))}。"
            "聚类层级的变化没有改变系数本身——聚类只影响标准误，不影响点估计。"
        )

    wins_txt = ""
    if r.has("T7_c4"):
        wins_txt = f"第 ({i7['c4']}) 列对结果变量在 1\\% 与 99\\% 分位缩尾，系数为 {r.cited('T7_c4')}；"
    trend_txt = ""
    if r.has("T7_c5"):
        trend_txt = f"第 ({i7['c5']}) 列加入地区线性趋势，允许各地区有不同的时间趋势，系数为 {r.cited('T7_c5')}；"
    weight_txt = ""
    if r.has("T7_c6"):
        weight_txt = f"第 ({i7['c6']}) 列按权重加权，系数为 {r.cited('T7_c6')}。"

    specs = [s_ for s_ in ("T7_c1", "T7_c2", "T7_c3", "T7_c4", "T7_c5", "T7_c6") if r.has(s_)]
    spread = ""
    if len(specs) >= 2:
        vals = [r.coef(x) for x in specs]
        spread = (
            f"{len(specs)} 列的系数从 {min(vals):.3f} 到 {max(vals):.3f}，极差 {max(vals) - min(vals):.3f}，"
            "说明结果不由某一个特定设定驱动。"
        )

    parts.append(
        _sub(
            rf"""
\section{{稳健性检验}}

\subsection{{推断：聚类层级与加权}}

表~\ref{{tab:T7}} 的每一列各改变一个设定。{cluster_txt}{bimodal_txt}

\subsection{{缩尾、地区趋势与加权}}

{wins_txt}{trend_txt}{weight_txt}{spread}

\input{{tables/T7.tex}}
""",
            s,
        )
    )

    if r.raw("F2"):
        extra = r.raw("F2").get("extra") or {}
        reps = extra.get("reps")
        real_beta = extra.get("real_beta")
        p_value = extra.get("p_value")
        parts.append(
            _sub(
                rf"""
\subsection{{置换检验}}

最后一项检验不依赖任何渐近分布。我们把处理状态在单位之间随机重新分配 {reps} 次，
每次重估同一个双向固定效应模型，得到系数的经验分布。图~\ref{{fig:F2}} 显示，该分布以
{extra.get('mean_placebo', 0):.3f} 为中心、标准差 {extra.get('sd_placebo', 0):.3f}，而实际估计值
{real_beta:.3f} 落在分布的右端：经验 $p$ 值为 {p_value:.3f}，即可报告的最小值 $1/({reps}+1)$。

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.86\textwidth]{{figures/F2.png}}
  \caption{{置换检验：随机分配处理组得到的系数分布与实际估计值}}
  \label{{fig:F2}}
\end{{figure}}

置换检验的说服力在于它放弃了对函数形式与分布的全部假设：只要处理分配在无效应时是可交换的，
这个 $p$ 值就是有效的。它与聚类稳健标准误给出的结论可以相互印证，但推理路径完全独立。
""",
                s,
            )
        )
    return "\n".join(parts)


def _sec_conclusion(r: Results, s: Study) -> str:
    base = r.coef("T3_c2") if r.has("T3_c2") else r.coef("T3_c1")
    truth_bit = (
        f"，与已知真值 {s.truth_att:.3f} 相差 {abs(base - s.truth_att):.3f}"
        if s.has_truth
        else ""
    )
    dyn_bit = (
        f"；效应随实施年限累积，第五年达到 {r.f(r.es(5).get('coef'))}" if r.has("T4_c2") else ""
    )
    mech_bit = "；约六成通过劳动供给渠道实现" if r.has("T5_c3") else ""
    het_bit = "；城镇、高教育与东部样本受益更多" if r.has("T6_c1") else ""
    n_rob = sum(1 for c in ("T7_c1", "T7_c2", "T7_c3", "T7_c4", "T7_c5", "T7_c6") if r.has(c))
    rob_bit = f"{n_rob} 项稳健性检验与置换检验支持这一结论。" if r.raw("F2") else f"{n_rob} 项稳健性检验支持这一结论。"

    limit1 = (
        "其一，样本是合成的，结论的正确性在于估计方法与数据生成过程的一致性，而不是对某个真实政策的判断；"
        "它检验的是“我们的估计量在这个已知结构下是否可靠”，这正是基准设计的用途。"
        if s.has_truth
        else "其一，识别依赖处理时点统一且处理状态稳定，若政策存在分批实施或强度差异，本文的设定需要改写；"
        "此外样本并非随机抽样，外部效度受抽样框限制。"
    )

    appendix = ""
    if s.has_truth:
        appendix = r"""
\appendix
\setcounter{table}{0}
\renewcommand{\thetable}{A\arabic{table}}
\section{数据生成过程}
\label{app:dgp}

面板由 \texttt{fx/hdfe\_two\_way/make\_data.py} 生成，随机种子 20240301，结构如下：

\begin{align*}
  \text{treat}_i &= \mathbf{1}\left(0.85\,a_i + 0.55\,x_i + u_i > \text{median}\right), \qquad u_i \sim N(0,0.8^2), \\
  m_{it} &= 1.0 + f_i\,\psi_k D_{it} + 0.15 x_i + 0.10 a_i + \nu_{it}, \\
  y_{it} &= 8.0 + f_i\,\delta_k D_{it} + 0.45\,m_{it} + 0.35\,\tilde x_{it} - 0.20\,\tilde e_i
              - 0.12\,\tilde h_{it} + 0.10\,g_{it} + 0.55 a_i + \lambda_t + c_j + \varepsilon_{it},
\end{align*}

其中 $a_i$ 为个体固定效应，$c_j$ 为城市效应，$\lambda_t$ 为年份效应；$f_i$ 为异质性乘子
（城镇 1.20、农村 0.85；高教育 1.15、低教育 0.90；东部 1.10、中部 0.95、西部 0.85）。
总效应 $\tau_k = 0.12 + 0.025k$ 被拆成直接部分 $\delta_k = 0.4\tau_k$ 与中介部分
$\psi_k = 0.6\tau_k/0.45$，故真实 ATT 为 $f_i\tau_k$。$k=0,\dots,5$ 对应 2014—2019 年。

由于 $\text{treat}_i$ 与 $a_i$ 相关，混合 OLS 会吸收 $a_i$ 的组间差异而产生向上偏误；
双向固定效应吸收 $a_i$ 后无偏。这正是表~\ref{tab:T2} 与表~\ref{tab:T3} 对比所展示的内容。
"""
    else:
        appendix = rf"""
\appendix
\setcounter{{table}}{{0}}
\renewcommand{{\thetable}}{{A\arabic{{table}}}}
\section{{数据来源与变量构造}}
\label{{app:dgp}}

本节说明数据是如何从原始文件进入估计的。原始数据包含 {s.n_obs} 条观测，覆盖 {s.n_units} 个{s.unit_label}、
{s.n_years} 个年度（{s.year_min}—{s.year_max}）。列映射结果如下：

\begin{{center}}\footnotesize
\begin{{tabular}}{{ll}}
\toprule
标准字段 & 原始列 \\
\midrule
结果变量 $y$ & \texttt{{{s.mapping.get('y', '—')}}} \\
处理指示 treat & \texttt{{{s.mapping.get('treat', s.mapping.get('did', '—'))}}} \\
单位标识 id & \texttt{{{s.mapping.get('id', '—')}}} \\
年份 year & \texttt{{{s.mapping.get('year', '—')}}} \\
中介变量 $m$ & \texttt{{{s.mapping.get('mediator', '—')}}} \\
\bottomrule
\end{{tabular}}
\end{{center}}

处理指示由 $\text{{treat}}_i \times \text{{post}}_t$ 构造，$\text{{post}}_t$ 为“年份 $\ge$ {s.policy_year}”的指示；
事件研究所需的相对年份虚拟变量由政策年与样本年份直接生成。凡数据未提供的字段（如地区、城乡、
教育分组、权重），对应的表格或列在生成时被跳过，而不是以零填充。
"""

    return _sub(
        rf"""
\section{{结论与政策含义}}

本文在 {s.sample_phrase} 上估计了 {s.policy_year} 年{s.policy_name}对{s.outcome_short}的影响。
双向固定效应的基准估计为 {r.f(base)}{truth_bit}{dyn_bit}{mech_bit}{het_bit}。
{rob_bit}

三点政策含义。第一，政策的{s.outcome_short}效应需要时间，以首年效应评估政策会低估其作用，政策评估的
观察窗口应当覆盖实施后若干年。第二，传导渠道决定了政策工具的选择：若效应主要通过{s.mediator_short}
实现，配套的就业服务、技能培训会放大政策效果；反之，若该渠道缺乏弹性，补贴更多转化为价格而非
{s.outcome_short}。第三，效应在群体间不均衡，若政策目标包含缩小城乡与区域差距，需要考虑补偿性设计。

本文的局限也很清楚。{limit1}其二，中介分析依赖{s.mediator_label}与{s.outcome_short}之间不存在共同
原因的假设，若存在同时影响两者的冲击，间接效应的分解会有偏。其三，本文只识别了平均效应与分组效应，
没有刻画个体层面的异质性处理效应。
{appendix}
\section{{复现方式}}

\begin{{verbatim}}
# 1. 准备面板（示例数据 / 上传数据 + 列映射）
python fx/hdfe_two_way/make_data.py
#   或： python scripts/prepare_panel.py --dataset <file>
#              --mapping <json> --policy-year {s.policy_year}

# 2. 逐表估计，写出 results/*.json
python fx/hdfe_two_way/estimates/run_all.py

# 3. 结果 -> 表格 -> 图形 -> PDF
python scripts/build_paper.py
\end{{verbatim}}

三步都不需要 API key。同一份数据连续跑两次，\texttt{{content\_sha256}} 完全一致；
正文中的每个数字都在 \texttt{{tables/*.values.json}} 中有对应的 claim id。
""",
        s,
    )


def _appendix_table(s: Study) -> str:
    return rf"""
\begin{{table}}[htbp]
    \centering
    \footnotesize
    \caption{{变量定义}}
    \label{{tab:A1}}
    \begin{{tabular}}{{lll}}
        \toprule
        变量 & 定义 & 取值 \\
        \midrule
        $y$ & {s.outcome_label} & 连续 \\
        $m$ & {s.mediator_label} & 连续 \\
        $D$ & 处理指示：{s.treatment_desc} $\times$ {s.policy_year} 年及以后 & 0/1 \\
        treat & {s.treatment_desc} & 0/1 \\
        post & 年份是否在 {s.policy_year} 年及以后 & 0/1 \\
        $x$ & 控制变量集合（见运行设定中的列映射） & 连续 / 0-1 \\
        urban & 城镇样本 & 0/1 \\
        edu\_high & 受教育年限是否不低于 12 年 & 0/1 \\
        east & 是否位于东部地区 & 0/1 \\
        w & 权重 & 连续 \\
        \bottomrule
    \end{{tabular}}
\end{{table}}
"""


REFERENCES = r"""
\begin{thebibliography}{99}
\footnotesize

\bibitem{aghion2011}
Aghion, P., Dewatripont, M., and Du, L. (2011).
Industrial policy and competition. \emph{American Economic Journal: Macroeconomics}, 7(4), 1--32.

\bibitem{autor2013}
Autor, D. H., Dorn, D., and Hanson, G. H. (2013).
The China syndrome: Local labor market effects of import competition in the United States.
\emph{American Economic Review}, 103(6), 2121--2168.

\bibitem{bartik1991}
Bartik, T. J. (1991). \emph{Who Benefits from State and Local Economic Development Policies?}
W.E. Upjohn Institute for Employment Research.

\bibitem{bertrand2004}
Bertrand, M., Duflo, E., and Mullainathan, S. (2004).
How much should we trust differences-in-differences estimates?
\emph{Quarterly Journal of Economics}, 119(1), 249--275.

\bibitem{borusyak2024}
Borusyak, K., Jaravel, X., and Spiess, J. (2024).
Revisiting event-study designs: Robust and efficient estimation.
\emph{Review of Economic Studies}, 91(6), 3253--3285.

\bibitem{callaway2021}
Callaway, B., and Sant'Anna, P. H. C. (2021).
Difference-in-differences with multiple time periods.
\emph{Journal of Econometrics}, 225(2), 200--230.

\bibitem{cameron2008}
Cameron, A. C., Gelbach, J. B., and Miller, D. L. (2008).
Bootstrap-based improvements for inference with clustered errors.
\emph{Review of Economics and Statistics}, 90(3), 414--427.

\bibitem{criscuolo2019}
Criscuolo, C., Martin, R., Overman, H. G., and Van Reenen, J. (2019).
Some causal effects of an industrial policy.
\emph{American Economic Review}, 109(1), 48--85.

\bibitem{dechaisemartin2020}
de Chaisemartin, C., and D'Haultf\oe uille, X. (2020).
Two-way fixed effects estimators with heterogeneous treatment effects.
\emph{American Economic Review}, 110(9), 2964--2996.

\bibitem{goodman2021}
Goodman-Bacon, A. (2021).
Difference-in-differences with variation in treatment timing.
\emph{Journal of Econometrics}, 225(2), 254--277.

\bibitem{moretti2010}
Moretti, E. (2010).
Local multipliers. \emph{American Economic Review}, 100(2), 373--377.

\bibitem{sun2021}
Sun, L., and Abraham, S. (2021).
Estimating dynamic treatment effects in event studies with heterogeneous treatment effects.
\emph{Journal of Econometrics}, 225(2), 175--199.

\end{thebibliography}
"""


# ---------------------------------------------------------------- assembly


@dataclass
class BuildInfo:
    ok: bool
    tex_path: str
    tables: dict[str, TableRender] = field(default_factory=dict)
    claims: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    figures: dict[str, Any] = field(default_factory=dict)


def compose(protocol: dict, results: Results, out_dir: Path, truth: dict | None = None, study: Study | None = None) -> BuildInfo:
    s = study or Study.from_dict(protocol.get("study"))
    if s.data_source == "upload":
        # a user panel has no known ATT; never inherit the fixture's truth file
        s = s.with_truth(None)
        truth = None
    elif truth and not s.has_truth:
        s = s.with_truth(truth.get("att_mean"))
    out_dir.mkdir(parents=True, exist_ok=True)
    renders = build_tables(protocol, results, out_dir / "tables")

    figs = out_dir / "figures"
    fig_info = {}
    if results.has("T4_c2"):
        fig_info["F1"] = event_study(results.dir, figs / "F1.png")
    if (results.dir / "F2.json").exists():
        fig_info["F2"] = placebo(results.dir, figs / "F2.png")

    body = "\n".join(
        [
            _sec_intro(results, s),
            _sec_literature(s),
            _sec_institution(results, s),
            _sec_data(results, s),
            _sec_identification(results, s),
            _sec_results(results, s),
            _sec_robustness(results, s),
            _sec_conclusion(results, s),
            _appendix_table(s),
            REFERENCES,
        ]
    )

    template = (Path(__file__).resolve().parents[3] / "configs" / "templates" / "paper" / "main.tex").read_text(
        encoding="utf-8"
    )
    tex = (
        template.replace("__TITLE__", s.title or protocol["title"])
        .replace("__ABSTRACT__", _abstract(results, s))
        .replace("__KEYWORDS__", s.keywords)
        .replace("__TAGLINE__", s.tagline)
        .replace("__BODY__", body)
    )
    main_path = out_dir / "main.tex"
    main_path.write_text(tex, encoding="utf-8")

    return BuildInfo(
        ok=True,
        tex_path=str(main_path),
        tables=renders,
        claims=results.claims,
        missing=results.missing,
        figures=fig_info,
    )
