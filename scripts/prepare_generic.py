"""把「用户的数据 + 用户的研究设计」整理成分析面板。

与 ``prepare_panel.py`` 的区别：那一份服务于固定协议的 DID 脚本，把列重命名成
``y``/``D``/``x_1``；这一份服务于任意模型设定，只保留设计里点到的列，并把列名换成
公式可解析的标识符，原始名称存进 ``panel_info.json``。下游（估计、表格、正文）都读
那份 info，因此中文列名、Stata 导出的奇怪名字都不会漏到 LaTeX 里。

    python scripts/prepare_generic.py --dataset data/uploads/x.dta \
        --design runs/<id>/design.json --out runs/<id>/data/panel.csv \
        --info runs/<id>/data/panel_info.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.design import ROLE_STEM, Design, sanitise  # noqa: E402


def read_any(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".dta":
        df = pd.read_stata(path, convert_categoricals=False)
    elif suffix in {".tsv", ".tab"}:
        df = pd.read_csv(path, sep="\t")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df.loc[:, [c for c in df.columns if c and not str(c).startswith("Unnamed")]]


def to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    cleaned = s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def to_codes(s: pd.Series) -> tuple[pd.Series, int, list[str]]:
    """类别列 → 整数编码；返回编码、类别数与类别原值（按编码顺序）。

    第三个返回值让下游能把「东/中/西」这类用户可读的取值翻译回面板里的 0/1/2，
    否则多分类分组会在 prepare 编码后找不到取值，整组被判成 no_variation。
    """
    codes, uniques = pd.factorize(s.astype(str), sort=True)
    out = pd.Series(codes, index=s.index).astype("float64")
    out[codes < 0] = np.nan
    return out, int(len(uniques)), [str(v) for v in uniques]


def find_time_column(resolved: dict, labels: dict[str, str]) -> str | None:
    """在固定效应与聚类列里找年份列。

    真实数据的年份列名千奇百怪：``year``、``年份``、``appli_year``、``统计年度``。
    只认精确匹配会让"聚类到年份"和"事件研究"这两件事悄悄失效，所以放宽到后缀与包含。
    """
    candidates = [c for c in (resolved.get("fe") or []) + [resolved.get("cluster")] if c]
    for col in candidates:
        name = str(labels.get(col, col)).strip().lower()
        if name in {"year", "年份", "年度", "统计年度", "年份编码"} or name.endswith("year") or "年份" in name:
            return col
    return None


def build(df: pd.DataFrame, design: Design) -> tuple[pd.DataFrame, dict]:
    notes: list[str] = []
    used: set[str] = set()
    resolved: dict = {
        "outcome": None, "key": [], "controls": [], "fe": [], "groups": [],
        "mediators": [], "aux": [], "cluster": None, "weight": None, "alt_outcome": None,
    }
    labels: dict[str, str] = {}
    roles: dict[str, str] = {}
    binary: dict[str, bool] = {}
    ranges: dict[str, dict] = {}
    # 类别列编码后的原值顺序（"东部/中部/西部" -> 0/1/2），供估计层翻译分组取值
    category_values: dict[str, list[str]] = {}

    by_col: dict[str, str] = {}
    counters: dict[str, int] = {}

    def add(col: str, role: str) -> str | None:
        if not col or col not in df.columns:
            notes.append(f"列 {col} 不在文件里，已跳过（角色 {role}）")
            return None
        if col in by_col:  # 同一列被两个角色用到（如 企业编号 既是固定效应又是聚类）
            return by_col[col]
        import re

        text = re.sub(r"[^0-9A-Za-z_]+", "_", str(col)).strip("_")
        if not re.search(r"[A-Za-z]", text):
            stem = ROLE_STEM.get(role, "v")
            counters[stem] = counters.get(stem, 0) + 1
            text = f"{stem}{counters[stem]}" if stem in {"k", "x", "fe", "g", "m", "t", "z"} else stem
        name = sanitise(text, used)
        labels[name] = col
        roles[name] = role
        by_col[col] = name
        return name

    def take_numeric(col: str, role: str) -> tuple[str, pd.Series] | None:
        name = add(col, role)
        if name is None:
            return None
        raw = df[col]
        series = to_numeric(raw)
        if series.notna().sum() == 0 or (pd.api.types.is_numeric_dtype(raw) is False and series.isna().mean() > 0.9):
            series, k, uniques = to_codes(raw)
            category_values[name] = uniques
            notes.append(f"{col} 按类别编码为整数（{k} 类）")
        return name, series

    def put(col: str, role: str, *, min_nunique: int = 0, max_missing: float = 1.0) -> str | None:
        got = take_numeric(col, role)
        if got is None:
            return None
        name, series = got
        if name in out.columns:  # 同一列被复用，值已经在表里
            return name
        if series.notna().mean() < (1 - max_missing):
            notes.append(f"{col} 缺失超过 {max_missing:.0%}，已剔除（角色 {role}）")
            return None
        if series.nunique(dropna=True) < max(min_nunique, 1):
            notes.append(f"{col} 只有一类取值，作为{role}没有意义，已跳过")
            return None
        out[name] = series
        values = series.dropna()
        binary[name] = bool(values.nunique() <= 2 and set(np.round(values.unique(), 6)) <= {0.0, 1.0})
        ranges[name] = {"min": float(values.min()), "max": float(values.max()), "n": int(values.nunique())}
        return name

    out = pd.DataFrame(index=df.index)

    # -- 按设计里点到的列逐项整理 -------------------------------------------
    # 角色的先后顺序决定了报错信息的可读性：因变量缺失必须直接终止。
    got = take_numeric(design.outcome or "", "outcome")
    if got is None:
        raise SystemExit("因变量缺失，无法整理数据")
    y_name, y_series = got
    out[y_name] = y_series
    found = y_series.dropna()
    binary[y_name] = bool(found.nunique() <= 2 and set(np.round(found.unique(), 6)) <= {0.0, 1.0})
    ranges[y_name] = {"min": float(found.min()), "max": float(found.max()), "n": int(found.nunique())}
    resolved["outcome"] = y_name

    for col in design.key:
        name = put(col, "key")
        if name:
            resolved["key"].append(name)

    for col in design.controls:
        if col in {design.outcome, *design.key}:
            continue
        name = put(col, "control", max_missing=0.5)
        if name:
            resolved["controls"].append(name)

    for col in design.fe:
        name = put(col, "fe", min_nunique=2)
        if name:
            resolved["fe"].append(name)

    for spec in design.het_specs():
        name = put(spec["var"], "group", min_nunique=2)
        if name:
            resolved["groups"].append(name)

    for col in design.mediators:
        if col in {design.outcome, *design.key}:
            notes.append(f"中介变量 {col} 与因变量或核心解释变量重复，已跳过")
            continue
        name = put(col, "mediator", max_missing=0.5)
        if name:
            resolved["mediators"].append(name)

    for spec in design.robust_specs():
        col = spec.get("var")
        if not col or col in by_col:
            continue
        role = "alt_outcome" if spec["kind"] == "alt" else ("weight" if spec["kind"] == "weight" else "aux")
        if spec["kind"] == "alt":
            name = put(col, "alt_outcome", max_missing=0.5)
            resolved["alt_outcome"] = resolved["alt_outcome"] or name
        else:
            put(col, role, max_missing=0.5)

    did = design.did_spec
    if did["enabled"] and did["treat"]:
        put(did["treat"], "aux", min_nunique=2)

    for role, col in (("cluster", design.cluster), ("weight", design.weight)):
        if not col:
            resolved[role] = resolved.get(role) or None
            continue
        name = add(col, role)
        if name is None:
            resolved[role] = None
            continue
        if name not in out.columns:
            series = to_numeric(df[col]) if role != "cluster" else to_codes(df[col].astype(str))[0]
            out[name] = series
        resolved[role] = name

    if not resolved.get("cluster"):
        # 用户没选聚类层级：按数据结构推断，并把"这是推断出来的"记进面板信息。
        # 面板数据里最自然的推断是按个体聚类——个体内的观测共享未观测的固定特征；
        # 连固定效应都没有（纯混合 OLS）时，聚类没有依据，退回异方差稳健（HC1）。
        fe_ids = [c for c in (resolved.get("fe") or []) if c]
        if fe_ids:
            resolved["cluster"] = fe_ids[0]
            resolved["cluster_default"] = True
            notes.append(
                f"未指定聚类层级：默认按第一个固定效应（{labels.get(fe_ids[0], fe_ids[0])}）聚类，"
                "不同标准误设定的比较见「标准误与估计方法」一节"
            )
        else:
            resolved["cluster"] = None
            resolved["cluster_default"] = True
            notes.append("未指定聚类层级且没有固定效应：标准误采用异方差稳健（HC1）")

    # -- 样本 ---------------------------------------------------------------
    # 列表删除只针对**基准设定**用到的列。中介变量、工具变量、替换指标缺一些值不该
    # 悄悄改掉基准样本——否则稳健性表与基准表比的就不是同一个样本了。
    n_before = len(out)
    model_cols = [resolved["outcome"], *(resolved.get("key") or []), *(resolved.get("controls") or [])]
    model_cols += [c for c in (resolved.get("fe") or []) + (resolved.get("groups") or []) if c]
    for c in ("cluster", "weight"):
        if resolved.get(c):
            model_cols.append(resolved[c])
    model_cols = list(dict.fromkeys(c for c in model_cols if c))

    year_col = find_time_column(resolved, labels)
    if design.year_min or design.year_max:
        if year_col is not None:
            lo = design.year_min if design.year_min is not None else -10**6
            hi = design.year_max if design.year_max is not None else 10**6
            keep = out[year_col].between(lo, hi)
            notes.append(
                f"按年份筛选 {int(lo) if design.year_min else '起'}—{int(hi) if design.year_max else '止'}，"
                f"剔除 {int((~keep).sum())} 行"
            )
            out = out[keep]
        else:
            notes.append("设定了年份区间但没找到年份列，区间筛选未执行")

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=model_cols)
    n_dropped = n_before - len(out)
    if n_dropped:
        notes.append(f"模型变量缺失剔除 {n_dropped} 行（{n_dropped / max(n_before, 1):.1%}）")
    if len(out) == 0:
        raise SystemExit("整理后没有可用观测：请检查因变量、核心解释变量与固定效应是否有共同覆盖的样本")

    # 单位 id 用来做组内滞后、安慰剂重抽、平衡面板判断。优先级：
    #   ① 名字一看就是个体（id / firm / 企业 …）；
    #   ② 用户选的聚类层级——但**不能是年份列**，否则"组内滞后"退化成"按年滞后"，
    #      即 order_cols 里出现两次同一列，pandas 会直接报"标签不唯一"；
    #   ③ 固定效应里取值最多的那一列（企业 id 通常比行业、地区细得多）。
    time_col = year_col
    unit = next(
        (c for c in (resolved.get("fe") or []) + [resolved.get("cluster")]
         if c and str(labels.get(c, "")).lower() in {"id", "firm", "企业", "单位", "企业编号", "申请人"}),
        None,
    )
    if unit is None:
        cl = resolved.get("cluster")
        if cl and cl != time_col:
            unit = cl
    if unit is None:
        ranked = sorted(
            ((ranges.get(c, {}).get("n", 0), c) for c in (resolved.get("fe") or []) if c and c != time_col),
            reverse=True,
        )
        unit = next((c for n, c in ranked if n >= 20), None)
        if unit:
            notes.append(f"没有单独的单位 id 列，组内运算按{ranges.get(unit, {}).get('n', 0)} 个取值的{labels.get(unit, unit)}分组")
    resolved["time"] = time_col
    resolved["unit"] = unit

    info = {
        "kind": "panel",
        "resolved": resolved,
        "labels": labels,
        "roles": roles,
        "binary": binary,
        "ranges": ranges,
        "category_values": category_values,
        "n_obs": int(len(out)),
        "n_dropped": int(n_dropped),
        "n_rows_raw": int(n_before),
        "n_units": int(out[unit].nunique()) if unit else None,
        "n_years": int(out[year_col].nunique()) if year_col else None,
        "year_min": int(out[year_col].min()) if year_col else None,
        "year_max": int(out[year_col].max()) if year_col else None,
        "balanced": bool(out.groupby(unit)[year_col].nunique().nunique() == 1) if unit and year_col else None,
        "columns": [{"name": n, "label": l, "role": roles[n]} for n, l in labels.items()],
        "notes": notes,
    }
    return out.reset_index(drop=True), info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", required=True)
    args = ap.parse_args()

    design = Design.load(Path(args.design))
    problems = design.validate()
    if problems:
        raise SystemExit("研究设计不完整：" + "；".join(problems))

    df = read_any(Path(args.dataset))
    panel, info = build(df, design)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, index=False, float_format="%.6f")
    Path(args.info).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[prepare] {len(panel)} 行 × {panel.shape[1]} 列 -> {out.name}")
    print(f"[prepare] 因变量={info['labels'][info['resolved']['outcome']]} "
          f"核心解释变量={[info['labels'][c] for c in info['resolved']['key']]} "
          f"控制变量={len(info['resolved']['controls'])} 个 "
          f"固定效应={[info['labels'][c] for c in info['resolved']['fe']]}")
    extra = []
    if info["resolved"].get("mediators"):
        extra.append(f"中介={[info['labels'][c] for c in info['resolved']['mediators']]}")
    if info["resolved"].get("groups"):
        extra.append(f"分组={[info['labels'][c] for c in info['resolved']['groups']]}")
    if info["resolved"].get("time"):
        extra.append(f"年份列={info['labels'][info['resolved']['time']]}")
    if extra:
        print("[prepare] " + "，".join(extra))
    for note in info["notes"]:
        print(f"[prepare] · {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
