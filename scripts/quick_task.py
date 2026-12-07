"""快速任务：一句需求 -> 几张表/图，不出论文、不写 do 文件。

跑在 *分析* 解释器（pandas）里，因为 Web 进程不背数据栈。契约很简单：
读 ``--path`` 的数据，按 ``--intent`` 里指定的 task 算，把一份 JSON 写到
``--out``。前端只认这份 JSON 里的 cards，不再理解业务。

    python scripts/quick_task.py --path data/用户面板示例.csv \
        --intent '{"task":"summary","vars":[]}' --out out.json

支持 7 类 task：summary / dist / corr / trend / group / reg / stepwise。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

MIN_OBS = 20
MAX_SUMMARY = 8
MAX_DIST = 3
MAX_CORR = 10
MAX_TREND = 4
MAX_GROUP = 4
MAX_REG_X = 3
HIST_BINS = 20


# ---------------------------------------------------------------- 读数据
def _read(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".dta":
        df = pd.read_stata(path, convert_categoricals=False)
    elif suffix in {".tsv", ".tab"}:
        df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = None
        for enc in ("utf-8-sig", "gbk", "utf-8"):
            try:
                df = pd.read_csv(path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("无法识别文件编码，请另存为 UTF-8 CSV")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _is_id_name(name: str) -> bool:
    n = str(name).strip().lower()
    if n in {"id", "firm_id", "stkcd", "code", "index", "no", "序号", "编号", "代码"}:
        return True
    return n.endswith(("编号", "代码", "序号", "_id")) or n.startswith(("id_", "id-"))


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    out, n = [], len(df)
    for c in df.columns:
        if _is_id_name(c):
            continue
        s = _num(df[c])
        if s.notna().sum() < max(MIN_OBS, int(n * 0.3)):
            continue
        if s.nunique(dropna=True) < 2:
            continue
        # 纯整数且几乎每行唯一 → 编号列（家庭编号、证券代码），不进统计
        if s.notna().all() and bool((s == s.round()).all()) and s.nunique() / max(1, len(s)) > 0.9:
            continue
        out.append(c)
    return out


def _year_col(df: pd.DataFrame, nums: list[str]) -> str | None:
    for c in nums:
        name = str(c).lower()
        if any(k in c for k in ("年份", "年度", "时间")) or name in {"year", "date", "time"} or name.endswith("year"):
            return c
    for c in nums:
        s = _num(df[c]).dropna()
        if s.empty or not bool((s == s.round()).all()):
            continue
        if 5 <= s.nunique() <= 60 and (s.max() - s.min()) <= s.nunique() * 2:
            return c
    return None


def _group_col(df: pd.DataFrame, nums: list[str], preferred: list[str]) -> str | None:
    # 用户点名的列优先，哪怕是 0/1 这种数值列（「按政策地区分组」）
    for c in preferred:
        if c in df.columns and (c not in nums or _num(df[c]).dropna().nunique() <= 10):
            return c
    for c in df.columns:
        if c in nums:
            continue
        if 2 <= df[c].dropna().nunique() <= 6:
            return c
    for c in nums:
        if 2 <= _num(df[c]).dropna().nunique() <= 6:
            return c
    return None


def _fmt(v, digits: int = 4) -> str:
    return "--" if v is None else f"{v:.{digits}f}"


def _f(v, digits: int | None = None) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, digits) if digits is not None else x


def _reading(jiedu: str = "", fenxi: str = "", jianyi: str = "") -> dict:
    """每张卡片配的三段文字。

    解读只说图和表上写着什么数；分析解释这些数为什么长这样、能推到哪一步；建议给出
    下一步该怎么做。分开写是为了不让读者把一句建议当成一个结论。
    """
    return {"jiedu": jiedu, "fenxi": fenxi, "jianyi": jianyi}


def _table(cid: str, title: str, columns: list[dict], rows: list[dict], note: str = "",
           reading: dict | None = None) -> dict:
    card = {"kind": "table", "id": cid, "title": title, "columns": columns, "rows": rows,
            "note": note}
    if reading:
        card["reading"] = reading
    return card


def _chart(cid: str, title: str, ctype: str, data: dict, note: str = "",
           reading: dict | None = None) -> dict:
    card = {"kind": "chart", "id": cid, "title": title, "chart": ctype, "data": data, "note": note}
    if reading:
        card["reading"] = reading
    return card


# ---------------------------------------------------------------- 六类任务
def _summary(df: pd.DataFrame, nums: list[str], year: str | None) -> tuple[str, list[dict]]:
    cols = [c for c in nums if c != year][:MAX_SUMMARY] or nums[:MAX_SUMMARY]
    rows = []
    for c in cols:
        s = _num(df[c]).dropna()
        if s.empty:
            continue
        rows.append({
            "var": c, "n": int(s.size), "mean": _f(s.mean(), 4), "p25": _f(s.quantile(0.25), 4),
            "p75": _f(s.quantile(0.75), 4), "sd": _f(s.std(), 4),
            "max": _f(s.max(), 4), "min": _f(s.min(), 4),
        })
    columns = [
        {"key": "var", "label": "变量", "align": "left"},
        {"key": "n", "label": "观测数", "digits": 0},
        {"key": "mean", "label": "均值"},
        {"key": "p25", "label": "P25"},
        {"key": "p75", "label": "P75"},
        {"key": "sd", "label": "标准差"},
        {"key": "max", "label": "最大值"},
        {"key": "min", "label": "最小值"},
    ]
    excluded = [c for c in df.columns if c not in cols]
    note = f"共 {len(rows)} 个数值变量，{int(len(df)):,} 行；未列入的列：{'、'.join(map(str, excluded[:8]))}" if excluded else ""

    # 解读要落到具体的变量上：只说"均值多少"没有信息，指出哪个变量最离散、
    # 哪个分布偏，读者才知道下一步该处理谁。
    def _is_dummy(r: dict) -> bool:
        """0/1 变量的"离散度""偏态"没有意义，不能拿来当例子。"""
        return r.get("p25") == 0 and r.get("p75") == 1

    spread = [
        (r["var"], (r["sd"] or 0) / (abs(r["mean"]) + 1e-12))
        for r in rows
        if r.get("sd") is not None and r.get("mean") is not None and not _is_dummy(r)
    ]
    top = max(spread, key=lambda x: x[1]) if spread else None
    tail_right = [
        r["var"]
        for r in rows
        if None not in (r["mean"], r["p25"], r["p75"])
        and not _is_dummy(r)
        and (r["p75"] - r["mean"]) > 1.5 * (r["mean"] - r["p25"]) > 0
    ]
    flat = [r["var"] for r in rows if None not in (r["p25"], r["p75"]) and abs(r["p75"] - r["p25"]) < 1e-9]

    jiedu = f"{int(len(df)):,} 行数据、{len(rows)} 个数值变量的分布。"
    dummies = [r["var"] for r in rows if _is_dummy(r)]
    if top:
        jiedu += f"其中 {top[0]} 的相对离散度（标准差/均值）最高，为 {top[1]:.2f}；"
    if tail_right:
        jiedu += (
            f"{'、'.join(tail_right[:3])} 的均值明显高于 P25—P75 区间的中点，分布右偏，"
            "说明存在少数取值很大的观测。"
        )
    elif spread:
        jiedu += "其余变量的均值都落在 P25—P75 的中点附近，分布大致对称。"
    if dummies:
        jiedu += f"{'、'.join(dummies[:3])} 是 0/1 变量，只适合看均值（即取值 1 的比例），不适合谈偏态。"
    fenxi = (
        "均值与 P25/P75 一起看，能判断两件事：变异够不够、极端值会不会主导结果。"
        "标准差远大于均值的变量，其回归系数对个别观测非常敏感；"
    )
    if flat:
        fenxi += f"{'、'.join(flat[:3])} 的 P25 与 P75 几乎相同，说明这些变量在样本里没什么变异，回归估出的系数会很不精确。"
    else:
        fenxi += "P25 与 P75 之间有实质跨度，说明样本内部存在可利用的变异。"
    jianyi = (
        "建模前建议先做三件事：对右偏的收入/规模类变量取对数；对两端按 1%/99% 缩尾；"
        "核对最大值与最小值是否与量纲一致（比例变量出现大于 1 的取值通常是记录错误）。"
        "这几步不改变研究问题，但会明显改变系数的稳定性。"
    )
    return "描述性统计", [
        _table("Q1", "描述性统计", columns, rows, note,
               reading=_reading(jiedu, fenxi, jianyi))
    ]


def _dist(df: pd.DataFrame, nums: list[str]) -> tuple[str, list[dict]]:
    series = []
    for c in nums[:MAX_DIST]:
        s = _num(df[c]).dropna()
        if s.empty or s.nunique() < 2:
            continue
        counts, edges = np.histogram(s.to_numpy(), bins=HIST_BINS)
        bins = [[_f(edges[i], 6), _f(edges[i + 1], 6), int(counts[i])] for i in range(len(counts))]
        series.append({"name": c, "bins": bins, "mean": _f(s.mean(), 4), "median": _f(s.median(), 4),
                       "n": int(s.size)})
    if not series:
        raise ValueError("没有可画分布的数值变量")
    first = series[0]
    lo, hi = _f(first["bins"][0][0], 3), _f(first["bins"][-1][1], 3)
    mean, median = first["mean"], first["median"]
    shape = (
        "右偏（均值高于中位数，右尾更长）"
        if mean is not None and median is not None and mean > median * 1.02
        else "左偏（均值低于中位数，左尾更长）"
        if mean is not None and median is not None and mean < median * 0.98
        else "近似对称"
    )
    peaks = sum(
        1
        for i in range(1, len(first["bins"]) - 1)
        if first["bins"][i][2] >= first["bins"][i - 1][2]
        and first["bins"][i][2] >= first["bins"][i + 1][2]
        and first["bins"][i][2] > 0.15 * max(b[2] for b in first["bins"])
    )
    jiedu = (
        f"{first['name']} 有 {first['n']} 个有效观测，均值 {first['mean']}、中位数 {first['median']}，"
        f"分布{shape}，取值范围约 {lo} 到 {hi}。"
    )
    if len(series) > 1:
        jiedu += f"同图还画了 {'、'.join(s['name'] for s in series[1:])}。"
    fenxi = (
        ("均值与中位数的差距说明尾部把均值拉动了：这类变量用均值描述会高估典型水平。"
         if shape.startswith("右偏")
         else "均值与中位数接近，均值和分位数给出的信息一致。" if shape.startswith("近似")
         else "均值低于中位数，左侧尾部较厚，可能存在一批取值明显偏小的观测。")
        + (f"直方图出现约 {peaks} 个峰，提示样本里可能混着几类不同单位，值得按类别拆开看。"
           if peaks >= 2 else "直方图是单峰的，没有明显的混合分布迹象。")
    )
    jianyi = (
        "如果分布明显偏斜，建议先取对数或按 1%/99% 缩尾再进回归，否则少数极端值会主导系数；"
        "如果关心的正是分布两端（而不是平均水平），应改用分位数回归，"
        "并把 25/50/75 分位的结果并列报告。"
    )
    card = _chart("Q1", f"{'、'.join(x['name'] for x in series)} 的分布", "hist", {"series": series},
                  "柱高为该区间的观测数；虚线是均值，点线是中位数。",
                  reading=_reading(jiedu, fenxi, jianyi))
    return "变量分布", [card]


def _corr(df: pd.DataFrame, nums: list[str], preferred: list[str], year: str | None = None) -> tuple[str, list[dict]]:
    cols = [c for c in preferred if c in nums][:MAX_CORR]
    if len(cols) < 2:
        # 只点了一个变量 / 没点名：退回全部数值列，否则「算相关」永远报错
        cols = [c for c in nums if c != year][:MAX_CORR]
    if len(cols) < 2:
        raise ValueError("至少需要两个数值变量才能算相关")
    sub = pd.DataFrame({c: _num(df[c]) for c in cols})
    m = sub.corr()
    labels = list(m.columns)
    matrix = [[_f(m.iloc[i, j], 3) for j in range(len(cols))] for i in range(len(cols))]
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = _f(m.iloc[i, j], 3)
            if r is not None:
                pairs.append({"a": labels[i], "b": labels[j], "r": r, "n": int(sub[[labels[i], labels[j]]].dropna().shape[0])})
    pairs.sort(key=lambda x: -abs(x["r"]))
    strong = [p for p in pairs if abs(p["r"]) >= 0.5]
    worst = pairs[0] if pairs else None
    high = [p for p in pairs if abs(p["r"]) >= 0.8]
    # 先拼好再插值：3.11 的 f-string 不允许表达式里再出现同一种引号
    high_txt = "、".join(f"{p['a']}—{p['b']}（{p['r']}）" for p in high[:3])
    jiedu = f"{len(cols)} 个变量两两之间的 Pearson 相关系数。"
    if worst:
        jiedu += (
            f"最强的一对是 {worst['a']} 与 {worst['b']}（$r = {worst['r']}$，"
            f"{worst['n']:,} 个完整观测），|r| 超过 0.5 的变量对共 {len(strong)} 个。"
        )
    fenxi = (
        "相关系数只描述线性同步程度，不区分谁是原因：两个变量同时被第三个因素驱动时，"
        "它们也会高度相关。"
        + (
            f"这里 {high_txt} 的 |r| 已超过 0.8，"
            "属于需要处理的共线性：同时放进回归会让各自的系数变得不稳定、标准误变大。"
            if high
            else "所有变量对的 |r| 都低于 0.8 的经验阈值，多重共线性不构成主要威胁，"
            "可以把它们同时放进同一个回归。"
        )
    )
    jianyi = (
        "如果两个变量度量的是同一个概念（如不同口径的规模指标），建议只保留一个，"
        "或把它们合成一个指数；如果确实要同时保留，应在回归后报告方差膨胀因子（VIF）"
        "与联合显著性检验，而不是逐个数 t 值。"
    )
    heat = _chart("Q1", "相关系数矩阵", "heat",
                  {"labels": labels, "matrix": matrix, "n": int(len(sub.dropna()))},
                  "蓝色为正相关、红色为负相关，颜色深浅表示 |r|。",
                  reading=_reading(jiedu, fenxi, jianyi))
    columns = [{"key": "a", "label": "变量 A", "align": "left"},
               {"key": "b", "label": "变量 B", "align": "left"},
               {"key": "r", "label": "相关系数", "digits": 3},
               {"key": "n", "label": "观测数", "digits": 0}]
    tab_note = "按 |r| 从大到小排列；观测数是这一对变量同时非缺失的行数，因此逐行可能不同。"
    tab = _table("Q2", "相关性最强的变量对", columns, pairs[:12], tab_note,
                 reading=_reading(
                     "上表把相关性最强的变量对单独列出来，方便按强度顺序检查是否存在"
                     "「同一概念被重复度量」的情况；观测数列的差异提示某些变量的缺失结构并不相同。",
                     "",
                     "逐对检查一遍：若某一对既高度相关、概念上又重合，优先考虑合并或剔除，"
                     "而不是把它们都留在模型里。",
                 ))
    return "相关性", [heat, tab]


def _trend(df: pd.DataFrame, nums: list[str], preferred: list[str], year: str | None) -> tuple[str, list[dict]]:
    if not year:
        raise ValueError("数据里没找到年份列（列名含“年份/year”，或 5–60 个连续整数）")
    pool = [c for c in nums if c != year]
    # 需求里提到「年份」时，命中的是时间轴本身，不能把它当成被画变量
    cols = [c for c in preferred if c in pool][:MAX_TREND] or pool[:MAX_TREND]
    work = pd.DataFrame({year: _num(df[year])})
    for c in cols:
        work[c] = _num(df[c])
    work = work.dropna(subset=[year])
    g = work.groupby(year, as_index=True)[cols].mean().dropna(how="all")
    if g.empty:
        raise ValueError("按年份汇总后没有数据")
    x = [int(v) if float(v) == int(v) else _f(v) for v in g.index]
    series = []
    for c in cols:
        pts = [[xx, _f(vv, 4)] for xx, vv in zip(x, g[c].tolist()) if vv is not None and _f(vv) is not None]
        if pts:
            series.append({"name": c, "points": pts})
    if not series:
        raise ValueError("没有可画的趋势序列")
    moves = []
    for sr in series:
        pts = sr["points"]
        if len(pts) >= 2 and pts[0][1] is not None and pts[-1][1] is not None:
            moves.append((sr["name"], pts[0][0], pts[0][1], pts[-1][0], pts[-1][1]))
    jiedu = (
        f"{len(series)} 个变量的年度截面均值，覆盖 {x[0]}—{x[-1]} 共 {len(x)} 个年份。" if x else ""
    )
    if moves:
        up = [m for m in moves if m[4] > m[2]]
        jiedu += (
            "；".join(
                f"{name} 从 {y0} 年的 {v0} 变为 {y1} 年的 {v1}"
                f"（{'上升' if v1 > v0 else '下降'} {abs(v1 - v0) / (abs(v0) + 1e-12):.0%}）"
                for name, y0, v0, y1, v1 in moves[:3]
            )
            + f"。{len(up)}/{len(moves)} 条序列总体上行。"
        )
    fenxi = (
        "趋势图最容易犯的错是把「共同上行」读成「某个变量的作用」。如果几条线同向变动，"
        "更可能是有共同的宏观冲击或统计口径变化在推动，而不是其中一条造成了另一条。"
        "样本年份越少，这种混杂越难排除。"
    )
    jianyi = (
        "做回归时应加入年份固定效应把这部分共同趋势吸收掉；如果关心的是「谁带动谁」，"
        "应对变量做去趋势或用增长率而不是水平值；报告趋势时最好同时给出起点与终点年份，"
        "避免用一条斜率概括整段时期。"
    )
    card = _chart("Q1", f"主要指标随 {year} 的变化", "line",
                  {"x": x, "x_label": str(year), "series": series},
                  f"每个点是该年份的截面均值；{len(series)} 个变量同图对比。",
                  reading=_reading(jiedu, fenxi, jianyi))
    return "时间趋势", [card]


def _group(df: pd.DataFrame, nums: list[str], preferred: list[str], year: str | None) -> tuple[str, list[dict]]:
    gcol = _group_col(df, nums, preferred)
    pool = [c for c in nums if c != year and c != gcol]
    base = pool[:MAX_GROUP] or nums[:MAX_GROUP]
    if not base:
        raise ValueError("没有可比较的数值变量")
    cut_note = ""
    if gcol is None:
        # 没有合适的分组列：按第一个变量的中位数切高低两组，至少能给出对比
        gcol = base[0]
        med = _num(df[gcol]).median()
        g = pd.Series(np.where(_num(df[gcol]) > med, "高于中位数", "低于中位数"), name="_grp")
        cut_note = f"数据里没有低基数分组列，这里按 {gcol} 的中位数（{_f(med, 4)}）切成高低两组。"
    else:
        g = df[gcol].astype("string").fillna("缺失").str.strip()
    work = pd.DataFrame({"_grp": g})
    for c in base:
        work[c] = _num(df[c])
    agg = work.groupby("_grp")[base].mean().dropna(how="all")
    groups = [str(i) for i in agg.index]
    series = [{"name": c, "values": [_f(v, 4) for v in agg[c].tolist()]} for c in base]
    counts = work.groupby("_grp").size().tolist()
    gaps = []
    for i, c in enumerate(base):
        vals = series[i]["values"]
        if len(vals) >= 2 and all(v is not None for v in vals):
            hi_i = max(range(len(vals)), key=lambda j: vals[j])
            lo_i = min(range(len(vals)), key=lambda j: vals[j])
            if groups[hi_i] != groups[lo_i]:
                gaps.append((c, vals[hi_i], groups[hi_i], vals[lo_i], groups[lo_i]))

    jiedu = (
        f"按 {gcol} 分成 {len(groups)} 组（"
        + "、".join(f"{g} 组 {int(n):,} 个观测" for g, n in zip(groups, counts))
        + "），图中与表中比较的是各组的变量均值。"
    )
    if gaps:
        jiedu += "；".join(
            f"{c} 在 {g_hi} 组最高（{v_hi}），在 {g_lo} 组最低（{v_lo}）"
            for c, v_hi, g_hi, v_lo, g_lo in gaps[:3]
        ) + "。"
    fenxi = (
        "组间均值差异只说明「不一样」，不说明「因为属于这一组所以不一样」：不同组的单位在规模、"
        "行业、年份构成上本来就可能不同，均值差距里混着这些构成差异。"
    )
    jianyi = (
        f"下一步建议做两件事：一是把 {gcol} 的虚拟变量或交互项放进回归，看差异在控制其他变量后"
        "是否还在；二是检查两组的时间构成是否可比（例如某组集中在政策年份之后），"
        "否则看到的分组差异可能只是时间差异。"
    )

    card = _chart("Q1", f"按 {gcol} 分组的均值比较", "bar",
                  {"groups": groups, "series": series, "group_label": str(gcol), "counts": [int(x) for x in counts]},
                  cut_note or f"每组取该组内均值；组标签来自 {gcol}。",
                  reading=_reading(jiedu, fenxi, jianyi))
    columns = [{"key": "group", "label": gcol, "align": "left"},
               {"key": "n", "label": "观测数", "digits": 0}]
    columns += [{"key": c, "label": c, "digits": 4} for c in base]
    rows = []
    for i, grp in enumerate(groups):
        row = {"group": grp, "n": int(counts[i])}
        for c, s in zip(base, series):
            row[c] = s["values"][i]
        rows.append(row)
    tab = _table("Q2", f"分组均值：{gcol}", columns, rows, "",
                 reading=_reading(
                     "表格把柱状图里的数值逐项列出，便于核对具体差距；每组观测数差别越大，"
                     "小样本那一组的均值越不稳定。",
                     "",
                     "若某组观测数明显偏少，先别急着解释它的均值，样本太小容易被个别观测带偏。",
                 ))
    return "分组比较", [card, tab]


def _reg(df: pd.DataFrame, nums: list[str], preferred: list[str], year: str | None) -> tuple[str, list[dict]]:
    pool = [c for c in nums if c != year]
    if len(pool) < 2:
        raise ValueError("至少需要两个数值变量才能做回归")
    # 中文「A 对 B 的影响」：A 是解释变量，B 是被解释变量
    y = preferred[-1] if len(preferred) >= 2 and preferred[-1] in pool else pool[-1]
    xs = [c for c in preferred[:-1] if c in pool and c != y][:MAX_REG_X]
    if not xs:
        xs = [c for c in pool if c != y][:MAX_REG_X]
    data = pd.DataFrame({c: _num(df[c]) for c in [y] + xs}).dropna()
    if len(data) < MIN_OBS:
        raise ValueError("有效样本不足，无法回归")
    import statsmodels.api as sm

    X = sm.add_constant(data[xs], has_constant="add")
    res = sm.OLS(data[y], X).fit(cov_type="HC1")
    terms = []
    for name in ["const"] + xs:
        b = float(res.params[name])
        se = float(res.bse[name])
        terms.append({
            "name": "常数项" if name == "const" else name,
            "coef": _f(b, 5), "se": _f(se, 5),
            "lo": _f(b - 1.96 * se, 5), "hi": _f(b + 1.96 * se, 5),
            "p": _f(res.pvalues[name], 4), "is_const": name == "const",
        })
    ms = [t for t in terms if not t["is_const"]]
    sig = [t for t in ms if t["p"] is not None and t["p"] < 0.05]
    finest = max(ms, key=lambda t: abs(t["coef"]) / (t["se"] + 1e-12)) if ms else None
    r2 = _f(res.rsquared, 4)

    jiedu = f"被解释变量为 {y}，样本 {len(data):,}，$R^2$ = {r2}。"
    if ms:
        jiedu += "；".join(
            f"{t['name']} 的系数为 {_fmt(t['coef'], 4)}（标准误 {_fmt(t['se'], 4)}，"
            f"$p$ = {_fmt(t['p'], 4)}）"
            for t in ms
        ) + f"。其中 {len(sig)}/{len(ms)} 个解释变量在 5% 水平上显著。"
    fenxi = (
        "系数读作「该变量每上升一个单位，被解释变量平均变化多少」，这是条件相关，不是因果效应："
        "模型里没有固定效应、也没有控制其他共同变化的因素，遗漏变量会同时进入系数与残差。"
    )
    if r2 is not None and r2 < 0.2:
        fenxi += f"$R^2$ 只有 {r2}，说明还有大量未观测因素在决定 {y}，系数的稳定性因此依赖样本构成。"
    if finest is not None:
        fenxi += f"估计最精确的是 {finest['name']}（系数与标准误之比最大），它的置信区间最窄。"
    jianyi = (
        "要把它当作研究结论，还差三步：加入可观测的控制变量、加入个体与时间固定效应、"
        "把标准误聚类到个体层面。这三步在「新建任务」里勾选后会自动写进论文与 Stata do 文件；"
        "若怀疑内生性，需要找工具变量做 2SLS，并报告 Anderson LM 与 Cragg–Donald F。"
    )
    forest = _chart("Q1", f"{y} 对各解释变量的回归系数", "forest",
                    {"terms": ms, "y": y, "xs": xs, "n": int(len(data)), "r2": r2},
                    "普通最小二乘，HC1 异方差稳健标准误；横线为 95% 置信区间。",
                    reading=_reading(jiedu, fenxi, jianyi))
    columns = [{"key": "name", "label": "变量", "align": "left"},
               {"key": "coef", "label": "系数", "digits": 4},
               {"key": "se", "label": "标准误", "digits": 4},
               {"key": "t", "label": "t 值", "digits": 2},
               {"key": "p", "label": "p 值", "digits": 4}]
    rows = []
    for t in terms:
        tval = (t["coef"] / t["se"]) if t["coef"] is not None and t["se"] else None
        rows.append({"name": t["name"], "coef": t["coef"], "se": t["se"], "t": _f(tval, 2), "p": t["p"]})
    tab = _table("Q2", "回归结果", columns, rows,
                 f"被解释变量：{y}；样本 {len(data):,}；R² = {r2}。这是快速回归，不等于论文里的完整设定。",
                 reading=_reading(
                     "表格给出每个系数的标准误与 t 值，t 值绝对值大于 1.96 大致对应 5% 水平显著；"
                     "常数项只用于定位截距，通常不作解释。",
                     "",
                     "若某个系数在加入其他变量后变号或不再显著，说明它原先捕捉的是别的变量的作用，"
                     "值得单独检验。",
                 ))
    return "简单回归", [forest, tab]


# ---------------------------------------------------------------- 入口
def build(df: pd.DataFrame, intent: dict) -> dict:
    task = str(intent.get("task") or "summary")
    nums = _numeric_cols(df)
    preferred = [str(c) for c in (intent.get("vars") or []) if c in df.columns]
    year = _year_col(df, nums)
    if task == "dist":
        title, cards = _dist(df, preferred or nums)
    elif task == "corr":
        title, cards = _corr(df, nums, preferred, year)
    elif task == "trend":
        title, cards = _trend(df, nums, preferred, year)
    elif task == "group":
        # 变量池仍用全部数值列，点名的列只当分组变量
        title, cards = _group(df, nums, preferred, year)
    elif task == "reg":
        title, cards = _reg(df, nums, preferred, year)
    else:
        title, cards = _summary(df, preferred or nums, year)
    return {
        "ok": True, "task": task, "title": title, "cards": cards,
        "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
        "numeric_cols": nums,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--intent", default="{}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    try:
        intent = json.loads(args.intent or "{}")
        df = _read(Path(args.path))
        payload = build(df, intent)
    except Exception as exc:  # noqa: BLE001 - 错误要原样回给前端
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    out.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
