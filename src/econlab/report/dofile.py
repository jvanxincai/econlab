"""把一次运行的设定翻译成可以直接跑的 Stata do 文件。

为什么要生成它：网页上给出的是一篇论文和一个 CSV，但审稿人/导师常问"你怎么跑的、
把代码给我"。这份 do 文件按 ``_plan.json`` 里**实际跑成的列**逐条还原命令，
所以它和论文里的表是同一套设定，而不是另写一份"看起来差不多"的示例代码。

刻意没做的事：
- 不复现论文里的文字与表格排版（那是 build_paper 的活），只复现估计。
- 不猜用户装了什么命令，缺的命令在文件开头一次性说明。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from econlab.design import Design
from econlab.study import Study

HEADER = """*==============================================================================
* {title}
* 由 econlab 自动生成 —— 与 runs/{run_id}/paper/main.pdf 中的表格同一套设定
* 生成时间无关随机性：命令、变量、固定效应、聚类层级都取自本次运行的 _plan.json
*
* 需要的外部命令（Stata 16+，首次运行前执行）：
*     ssc install reghdfe ftools estout winsor2
*     ssc install ivreghdfe ivreg2 ranktest     // 只有做 2SLS 时才需要
*     ssc install sgmediation                    // 只有用 sgmediation 版中介检验时才需要
*
* 用法：把下面的 global 路径改成你机器上的实际路径，然后
*     stata -b do analysis.do        或在 do-file 编辑器里整段运行
*==============================================================================

clear all
set more off
set linesize 120

global root  "{root}"
global data  "$root/panel.csv"          // build 出来的分析面板（已按模型名改好列名）
global out   "$root/tables"             // 表格输出目录
global y     {y}
global x     {x}
{controls_global}{fe_global}{cluster_global}
cap mkdir "$out"
"""


def _fmt_list(names: list[str]) -> str:
    return " ".join(names)


def _vce(cluster: str | None) -> str:
    """标准误选项。``cluster`` 用 ``+`` 连接表示双向聚类。"""
    if not cluster:
        # 没有聚类维度时退回异方差稳健：聚合到某个层面这件事本身要有依据，
        # 纯混合 OLS 没有面板结构可聚，硬凑一层只会让标准误看起来"更保守"而并无道理。
        return "vce(robust)"
    if "+" in cluster:
        # 双向聚类：Stata 17 起 vce(cluster id year) 直接支持
        dims = [c.strip() for c in cluster.split("+") if c.strip()]
        return "vce(cluster " + " ".join(dims) + ")"
    return f"vce(cluster {cluster})"


def _reg(
    y: str,
    keys: list[str],
    controls: list[str],
    fe: list[str],
    cluster: str | None,
    *,
    weight: str | None = None,
    extra_terms: list[str] | None = None,
    if_expr: str | None = None,
    absorb_extra: list[str] | None = None,
) -> str:
    """一条估计命令。无固定效应时退回 reg，免得用户为了一次 OLS 去装 reghdfe。"""
    rhs = keys + (extra_terms or []) + controls
    wgt = f" [aweight={weight}]" if weight else ""
    cond = f" if {if_expr}" if if_expr else ""
    if fe or absorb_extra:
        absorb = " ".join(fe + (absorb_extra or []))
        return f"reghdfe {y} {_fmt_list(rhs)}{wgt}{cond}, absorb({absorb}) {_vce(cluster)}"
    return f"reg {y} {_fmt_list(rhs)}{wgt}{cond}, {_vce(cluster)}"


def _esttab(cols: int, title: str, filename: str, mtitles: list[str]) -> str:
    names = " ".join(f"m{i}" for i in range(1, cols + 1))
    titles = " ".join(f'"{t}"' for t in mtitles)
    return (
        f'esttab {names} using "$out/{filename}", replace ///\n'
        f'    b(%9.3f) se(%9.3f) star(* 0.10 ** 0.05 *** 0.01) ///\n'
        f'    stats(N r2 r2_a, labels("观测数" "R2" "调整R2") fmt(%9.0fc %9.3f %9.3f)) ///\n'
        f'    mtitles({titles}) title("{title}") ///\n'
        f'    compress nogaps'
    )


def _het_condition(item: dict) -> tuple[str | None, str]:
    """把 t3 的列定义翻成 (需要先执行的 Stata 行, if 条件)。

    ``col`` 的尾字母就是这一列在组内的位置（``a`` 高、``b`` 低，多分类顺延到
    ``c``/``d``…，与 ``estimate_generic heterogeneity`` 的 ``_col_suffix`` 一致）。早先靠标签里
    有没有 ``\\leq`` 来判高低，用户自定义"国有/非国有"这种标签时判不出来，
    两列会被写成同一个 ``> cut`` 条件，导出的 do 文件根本复现不了低分组。
    """
    var = item.get("group_var") or item.get("group")
    mode = item.get("mode") or "binary"
    is_low = str(item.get("col") or "").endswith("b")

    if mode == "values":
        # 多分类逐组：面板里的分组列已被 prepare 编码成数值（0/1/2），
        # value 落盘的就是数值。能转成 float 就写数值条件，只有真字符串取值才加引号。
        val = item.get("value")
        if val is None:
            label = str(item.get("label") or "")
            tail = label.rsplit("=", 1)[-1].strip() if "=" in label else ""
            val = tail or "?"
        try:
            v = float(val)
            cond = str(int(v)) if v.is_integer() else f"{v:.10g}"
            return None, f"{var} == {cond}"
        except (TypeError, ValueError):
            v = str(val).replace("'", "")
            return None, f'{var} == "{v}"'

    if mode == "binary":
        val = item.get("value")
        if val is None:
            # 老版本 _plan.json 里没有 value：退回列名里的 "= 0/1" 写法
            label = str(item.get("label") or "")
            tail = label.rsplit("=", 1)[-1].strip() if "=" in label else ""
            try:
                val = float(tail)
            except ValueError:
                val = 0.0 if is_low else 1.0
        v = int(val) if float(val).is_integer() else val
        return None, f"{var} == {v}"

    cut = item.get("cut")
    if cut is not None:
        # 10 位有效数字：阈值常常是用户填的 0.35，也可能是 lnage 的中位数 2.197225，
        # 6 位会把后者截成 2.19722，和论文里的数字对不上。
        return None, f"{var} {'<=' if is_low else '>'} {float(cut):.10g}"

    # 没有落盘切点（老计划文件）：在 do 里现算一次，两组共用同一个 cut
    fn = "median" if mode in {"median", "cut"} else "mean"
    prelude = (
        f"quietly summarize {var}, detail\n"
        f"scalar cut_{var} = {'r(p50)' if fn == 'median' else 'r(mean)'}"
    )
    return prelude, f"{var} {'<=' if is_low else '>'} cut_{var}"


def render_do(
    *,
    design: Design,
    study: Study | None,
    panel_info: dict[str, Any],
    plan: dict[str, Any],
    run_id: str = "",
    root: str = ".",
) -> str:
    """返回 do 文件全文。"""
    labels = (panel_info or {}).get("labels") or {}
    resolved = (panel_info or {}).get("resolved") or {}
    ranges = (panel_info or {}).get("ranges") or {}

    def n_levels(col: str) -> int:
        return int(ranges.get(col, {}).get("n") or 0)
    y = design.outcome or (plan.get("outcome") or "y")
    keys = list(design.key or plan.get("key") or [])
    controls = list(design.controls or plan.get("controls") or [])
    fe = list(design.fe or plan.get("fe") or [])
    cluster = design.cluster or plan.get("cluster")
    weight = design.weight or plan.get("weight")
    time = resolved.get("time") or plan.get("time")
    unit = resolved.get("unit")

    def lab(col: str) -> str:
        text = labels.get(col) or col
        return text if text == col else f"{text}（{col}）"

    title = (study.title if study and study.title else "") or f"{y} ~ {' '.join(keys)}"
    parts: list[str] = [
        HEADER.format(
            title=title,
            run_id=run_id or "<run>",
            root=root,
            y=y,
            x=_fmt_list(keys),
            controls_global=(f'global ctrl  {_fmt_list(controls)}\n' if controls else "global ctrl  \n"),
            fe_global=(f'global fe    {_fmt_list(fe)}\n' if fe else "global fe    \n"),
            cluster_global=(f'global cl    {cluster}\n' if cluster else "global cl    \n"),
        )
    ]

    # ---- 0. 变量清单 ---------------------------------------------------------
    parts.append("*------------------------------------------------------------------------------")
    parts.append("* 0. 变量与样本")
    parts.append("*------------------------------------------------------------------------------")
    parts.append(f"* 观测：{panel_info.get('n_obs')}  单位：{panel_info.get('n_units')}  "
                 f"年份：{panel_info.get('n_years')}")
    parts.append(f"* 被解释变量 {lab(y)}")
    parts.append("* 核心解释变量 " + "、".join(lab(k) for k in keys))
    if controls:
        parts.append("* 控制变量 " + "、".join(lab(c) for c in controls))
    if fe:
        parts.append("* 固定效应 " + "、".join(lab(f) for f in fe))
    if cluster:
        parts.append(f"* 聚类层级 {lab(cluster)}")
    if unit:
        parts.append(f"* 单位 id {lab(unit)}；年份 {lab(time) if time else '（无）'}")
    parts.append("")
    parts.append('import delimited using "$data", clear case(preserve) varnames(1)')
    parts.append('* panel.csv 已按模型内列名落盘；若你直接用原始数据，这里补 rename 语句')
    parts.append("")

    # ---- 1. 预处理 -----------------------------------------------------------
    parts.append("*------------------------------------------------------------------------------")
    parts.append("* 1. 预处理：1%/99% 缩尾（只对连续变量，0/1 变量缩尾会把它压成常数）")
    parts.append("*------------------------------------------------------------------------------")
    continuous = [
        c for c in [y, *keys, *controls]
        if not ((panel_info.get("binary") or {}).get(c))
    ]
    if continuous:
        parts.append(f"winsor2 {_fmt_list(continuous)}, cuts(1 99) replace")
    else:
        parts.append("* 本次设定里没有连续变量需要缩尾")
    parts.append("")

    # ---- 2. 基准回归 ---------------------------------------------------------
    t2 = plan.get("t2") or []
    if t2:
        parts.append("*------------------------------------------------------------------------------")
        parts.append("* 2. 基准回归：逐列加控制变量 / 固定效应 / 换聚类层级")
        parts.append("*------------------------------------------------------------------------------")
        for i, col in enumerate(t2, start=1):
            ctrl = controls if col.get("controls") else []
            cl = col.get("cluster") or None
            if col.get("use_design_cluster"):
                cl = cluster
            cmd = _reg(y, keys, ctrl, list(col.get("fe") or []), cl, weight=col.get("weights") or weight)
            parts.append(f"* {col.get('label')}")
            parts.append(cmd)
            parts.append(f"eststo m{i}")
            parts.append("")
        parts.append(_esttab(len(t2), f"{title}：基准回归", "T2_baseline.rtf",
                             [c.get("label") or f"({i})" for i, c in enumerate(t2, start=1)]))
        parts.append("estimates clear")
        parts.append("")

    # ---- 2b. 标准误设定比较 ---------------------------------------------------
    t9 = plan.get("t9") or []
    if t9:
        parts.append("*------------------------------------------------------------------------------")
        parts.append("* 2b. 标准误设定比较：同一模型，只换固定效应与标准误")
        parts.append("*     论文《推断口径的选择》一节与此表逐列对应")
        parts.append("*------------------------------------------------------------------------------")
        for col in t9:
            # 表里的"标准误：个体/年份"是角色词，do 文件要落到具体列名上
            cl = col.get("cluster") or None
            se_txt = f"cluster {cl.replace(' + ', ' ')}" if cl else "robust"
            parts.append(f"* {col.get('label')}  —— 标准误：{se_txt}")
            # 第 (1) 列"裸混合 OLS"不含控制变量（controls=False），其余列全量。
            ctrl = controls if col.get("controls", True) else []
            parts.append(_reg(y, keys, ctrl, list(col.get("fe") or []), cl, weight=weight))
        parts.append("* 把上面几条命令的 _b[%s] 与 _se[%s] 抄进一张小表，就是论文里的 T9" % (keys[0], keys[0]))
        parts.append("")

    # ---- 3. 异质性 -----------------------------------------------------------
    t3 = plan.get("t3") or []
    if t3:
        parts.append("*------------------------------------------------------------------------------")
        parts.append("* 3. 异质性：分样本重估（每组一列，与论文中的表一一对应）")
        parts.append("*------------------------------------------------------------------------------")
        by_var: dict[str, list[dict]] = {}
        for item in t3:
            by_var.setdefault(item.get("group_var") or item.get("group") or "", []).append(item)
        for var, items in by_var.items():
            parts.append(f"*--- 按 {lab(var)} 分组 ---")
            for i, item in enumerate(items, start=1):
                prelude, cond = _het_condition(item)
                if prelude:
                    # 没有落盘切点时在 do 里现算：先 summarize 再分组，两组共用同一个 cut
                    parts.extend(prelude.splitlines())
                parts.append(f"* {item.get('label')}（N={item.get('n')}）")
                parts.append(_reg(y, keys, controls, fe, cluster, if_expr=cond))
                parts.append(f"eststo h{i}")
                parts.append("")
            parts.append(_esttab(len(items), f"异质性：按 {var} 分组",
                                 f"T3_{var}.rtf",
                                 [it.get("label") or f"({i})" for i, it in enumerate(items, start=1)]))
            parts.append("estimates clear")
            parts.append("")
        skipped = plan.get("t3_skipped") or []
        if skipped:
            parts.append("* 以下分组在本次运行里没有跑出来，原因已记在 _plan.json：")
            for item in skipped:
                parts.append(f"*   {item.get('label')} —— {item.get('reason')}")
            parts.append("")

    # ---- 4. 稳健性 -----------------------------------------------------------
    t4 = plan.get("t4") or []
    if t4:
        parts.append("*------------------------------------------------------------------------------")
        parts.append("* 4. 稳健性：每列只改一处，其余设定与基准相同")
        parts.append("*------------------------------------------------------------------------------")
        lagged_keys: list[str] = []
        for i, item in enumerate(t4, start=1):
            kind = item.get("kind")
            parts.append(f"* {item.get('label')} —— {item.get('detail') or '重复基准设定'}")
            if kind in {"base", None}:
                parts.append(_reg(y, keys, controls, fe, cluster, weight=weight))
            elif kind == "winsor":
                parts.append("* 缩尾已在第 1 步对全样本做过，这里等价于重复基准")
                parts.append(_reg(y, keys, controls, fe, cluster, weight=weight))
            elif kind == "alt":
                parts.append(_reg(item.get("var") or "", keys, controls, fe, cluster, weight=weight))
            elif kind == "replace_key":
                parts.append(_reg(y, [item.get("var") or keys[0]], controls, fe, cluster, weight=weight))
            elif kind == "lag":
                order = int(item.get("order") or 1)
                base = keys[0]
                new = f"L{order}_{base}"
                if new not in lagged_keys:
                    parts.append(f"xtset {unit or 'id'} {time or 'year'}")
                    parts.append(f"gen {new} = L{order}.{base}   // 组内滞后 {order} 期")
                    lagged_keys.append(new)
                parts.append(_reg(y, [new], controls, fe, cluster, weight=weight))
            elif kind == "subsample_year":
                lo, hi = item.get("year_min"), item.get("year_max")
                cond = " & ".join(
                    x for x in [
                        f"{time} >= {lo}" if lo is not None else "",
                        f"{time} <= {hi}" if hi is not None else "",
                    ] if x
                )
                parts.append(_reg(y, keys, controls, fe, cluster, weight=weight, if_expr=cond))
            elif kind == "subsample":
                parts.append(_reg(y, keys, controls, fe, cluster, weight=weight,
                                  if_expr=f"{item.get('var')} {item.get('op', '==')} {item.get('value')}"))
            elif kind == "iv":
                iv = item.get("instrument")
                parts.append(f"ivreghdfe {y} {_fmt_list(controls)} ({_fmt_list(keys)} = {iv}), "
                             f"absorb({_fmt_list(fe)}) {_vce(cluster)} first")
                # 论文 T4s 报的三个量，Stata 里分属两条命令：
                #   ivreghdfe ... first  -> 第一阶段 F / 偏 R2
                #   estat firststage, all forcenonrobust -> Anderson LM、Cragg-Donald F
                parts.append("* 识别与弱工具检验（对应论文表 T4s）")
                parts.append("estat firststage, all forcenonrobust   // Anderson 规范相关性 LM、Cragg-Donald Wald F")
                parts.append("* 若工具变量多于一个，再补过度识别检验：estat overid")
            elif kind == "weight":
                parts.append(_reg(y, keys, controls, fe, cluster, weight=item.get("weight")))
            elif kind == "quantile":
                # 一项一列：每列只跑计划里那一个分位点。早先一列摊三个 q，
                # 结果三个分位点各跑一遍、eststo 编号错位，导出的表根本对不上。
                q = float(item.get("q") or 0.5)
                small = [f for f in fe if 0 < n_levels(f) <= 60]
                big = [f for f in fe if f not in small]
                terms = " ".join(f"i.{f}" for f in small)
                parts.append(
                    f"qreg {y} {_fmt_list(keys + controls)}{(' ' + terms) if terms else ''}, "
                    f"quantile({q:g})"
                )
                if big:
                    parts.append(
                        f"* {('、'.join(big))} 的类别太多，分位数回归里没有放虚拟变量"
                        f"（与论文口径一致）；需要聚类标准误可换 qreg2 + cluster()"
                    )
            elif kind == "quadratic":
                sq = f"{keys[0]}_sq"
                parts.append(f"gen {sq} = {keys[0]}^2")
                parts.append(_reg(y, keys, controls, fe, cluster, weight=weight, extra_terms=[sq]))
            else:
                parts.append(_reg(y, keys, controls, fe, cluster, weight=weight))
            parts.append(f"eststo m{i}")
            parts.append("")
        parts.append(_esttab(len(t4), "稳健性检验", "T4_robustness.rtf",
                             [it.get("label") or f"({i})" for i, it in enumerate(t4, start=1)]))
        parts.append("estimates clear")
        parts.append("")
        skipped = plan.get("t4_skipped") or []
        if skipped:
            parts.append("* 以下检验没有进入表格，原因见 _plan.json：")
            for item in skipped:
                parts.append(f"*   {item.get('label')} —— {item.get('reason')}")
            parts.append("")

    # ---- 5. 中介 -------------------------------------------------------------
    mediators = list(design.mediators or [])
    if mediators:
        parts.append("*------------------------------------------------------------------------------")
        parts.append("* 5. 中介效应：三步法（Baron & Kenny）+ Sobel 检验")
        parts.append("*------------------------------------------------------------------------------")
        for m in mediators:
            parts.append(f"*--- 中介变量 {lab(m)} ---")
            parts.append("* 第一步：总效应 c")
            parts.append(_reg(y, keys, controls, fe, cluster))
            parts.append("scalar c_total = _b[%s]" % keys[0])
            parts.append("eststo s1")
            parts.append("")
            parts.append("* 第二步：解释变量 -> 中介变量 a")
            parts.append(_reg(m, keys, controls, fe, cluster))
            parts.append("scalar a_path = _b[%s]" % keys[0])
            parts.append("scalar a_se = _se[%s]" % keys[0])
            parts.append("eststo s2")
            parts.append("")
            parts.append("* 第三步：同时放入，得到 c' 与 b")
            parts.append(_reg(y, keys, controls + [m], fe, cluster))
            parts.append("scalar c_dir = _b[%s]" % keys[0])
            parts.append("scalar b_path = _b[%s]" % m)
            parts.append("scalar b_se = _se[%s]" % m)
            parts.append("eststo s3")
            parts.append("")
            parts.append("* Sobel / Goodman / Aroian 三个解析近似")
            parts.append("* 三者点估计相同，差别只在标准误里是否含 a_se^2 * b_se^2 这一项：")
            parts.append("*   Sobel  = sqrt(a^2 sb^2 + b^2 sa^2)")
            parts.append("*   Aroian = sqrt(... + sa^2 sb^2)   Goodman = sqrt(... - sa^2 sb^2)")
            parts.append("scalar v_sobel  = b_path^2 * a_se^2 + a_path^2 * b_se^2")
            parts.append("scalar v_aroian = v_sobel + a_se^2 * b_se^2")
            parts.append("scalar v_good   = v_sobel - a_se^2 * b_se^2")
            parts.append("scalar sobel_z  = (a_path * b_path) / sqrt(v_sobel)")
            parts.append("scalar aroian_z = (a_path * b_path) / sqrt(v_aroian)")
            parts.append("scalar goodman_z = (a_path * b_path) / sqrt(v_good)")
            parts.append('display "Sobel   z = " %6.3f sobel_z   ", p = " %6.4f 2*(1-normal(abs(sobel_z)))')
            parts.append('display "Aroian  z = " %6.3f aroian_z  ", p = " %6.4f 2*(1-normal(abs(aroian_z)))')
            parts.append('display "Goodman z = " %6.3f goodman_z ", p = " %6.4f 2*(1-normal(abs(goodman_z)))')
            parts.append('display "中介占比 = " %6.2f 100 * (a_path * b_path) / c_total "%"')
            parts.append("")
            parts.append("* Bootstrap 置信区间：按聚类层级重抽，取 2.5/97.5 百分位")
            parts.append("capture program drop bootmed")
            parts.append("program define bootmed, rclass")
            parts.append("    preserve")
            parts.append("    bsample, cluster(%s)" % (cluster or "id"))
            parts.append(_reg(m, keys, controls, fe, cluster))
            parts.append("    scalar ba = _b[%s]" % keys[0])
            parts.append(_reg(y, keys, controls + [m], fe, cluster))
            parts.append("    return scalar ab = ba * _b[%s]" % m)
            parts.append("    restore")
            parts.append("end")
            parts.append("bootstrap r(ab), reps(500) seed(20260101) nodots: bootmed")
            parts.append('display "Bootstrap 95% CI: [" %8.4f _b[r(ab)] - 1.96 * _se[r(ab)] ", " %8.4f _b[r(ab)] + 1.96 * _se[r(ab)] "]"')
            # esttab 的 %9.3f 是 Stata 的显示格式，对 Python 必须写成 %%9.3f，
            # 否则 % 格式化会把中介变量名（str）塞给 %9.3f 而直接抛 TypeError。
            parts.append('esttab s1 s2 s3 using "$out/T6_%s.rtf", replace b(%%9.3f) se(%%9.3f) ///\n'
                         '    star(* 0.10 ** 0.05 *** 0.01) stats(N r2, labels("观测数" "R2")) ///\n'
                         '    mtitles("(1) %s" "(2) %s" "(3) %s") compress nogaps' % (m, y, m, y))
            parts.append("estimates clear")
            parts.append("")

    # ---- 6. DID --------------------------------------------------------------
    did = design.did or {}
    if did.get("enabled") and did.get("treat"):
        treat = did["treat"]
        yr = did.get("policy_year") or design.policy_year
        window = int(did.get("event_window") or 3)
        placebo = int(did.get("placebo") or 40)
        parts.append("*------------------------------------------------------------------------------")
        parts.append("* 6. 双重差分：处理组 × 政策年")
        parts.append("*------------------------------------------------------------------------------")
        parts.append(f"gen post = {time} >= {yr}")
        parts.append(f"gen did  = {treat} * post")
        parts.append(f"* 静态两列：只放交乘项 / 再加控制变量与固定效应")
        parts.append(f"reghdfe {y} did, absorb({time}) {_vce(cluster)}")
        parts.append("eststo d1")
        parts.append(_reg(y, ["did"], controls, fe + ([time] if time and time not in fe else []), cluster))
        parts.append("eststo d2")
        parts.append(_esttab(2, "DID：静态效应", "T7_did.rtf", ["(1) 只放交乘项", "(2) 加控制与固定效应"]))
        parts.append("estimates clear")
        parts.append("")
        parts.append(f"* 事件研究：政策前后各 {window} 期，基期取 -1")
        parts.append(f"gen rel = {time} - {yr}")
        parts.append(f"forvalues k = {-window}/{-2} {{")
        parts.append(f"    gen pre_m{-1} = (rel == `k') * {treat}")
        parts.append("}")
        parts.append(f"forvalues k = 0/{window} {{")
        parts.append(f"    gen post_p`k' = (rel == `k') * {treat}")
        parts.append("}")
        parts.append("* 逐期系数与 95% 置信区间的图，用 coefplot 或把系数导出后自己画")
        parts.append("")
        parts.append(f"* 安慰剂：随机重抽处理组 {placebo} 次，看真实系数在分布中的位置")
        parts.append("set seed 20240101")
        parts.append("preserve")
        parts.append(f"forvalues r = 1/{placebo} {{")
        parts.append(f"    quietly bysort {unit or 'id'}: gen u = runiform() if _n == 1")
        parts.append(f"    quietly bysort {unit or 'id'} (u): replace u = u[1]")
        parts.append(f"    quietly gen fake_treat = (u > 0.5)")
        parts.append(f"    quietly gen fake_did = fake_treat * post")
        parts.append(f"    quietly reghdfe {y} fake_did, absorb({_fmt_list(fe or [time or 'year'])}) {_vce(cluster)}")
        parts.append("    quietly display _b[fake_did]")
        parts.append("    drop fake_treat fake_did")
        parts.append("}}")
        parts.append("restore")
        parts.append("")

    # ---- 7. 输出 -------------------------------------------------------------
    parts.append("*------------------------------------------------------------------------------")
    parts.append("* 7. 说明")
    parts.append("*------------------------------------------------------------------------------")
    parts.append("* 表格输出为 .rtf，可直接用 Word 打开；需要 LaTeX/Excel 版把 esttab 的")
    parts.append("* 扩展名换成 .tex / .csv 即可。")
    parts.append("* 论文里每个数字都能在 runs/<id>/results/*.json 找到对应条目（带 content_sha256）。")
    return "\n".join(parts) + "\n"


def write_do(path: Path, **kwargs: Any) -> Path:
    text = render_do(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
