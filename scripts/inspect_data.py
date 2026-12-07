"""Profile an uploaded dataset and guess the role of every column.

Runs under the *analysis* interpreter (pandas), because the web process must not
carry a data stack. The contract is a single JSON document on stdout: the HTTP
layer forwards it to the browser verbatim, and the browser builds its mapping
form from it. Nothing here writes files except the normalised ``.csv``.

    python scripts/inspect_data.py --path data/uploads/xxx.csv --out meta.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

MAX_PREVIEW = 8
YEAR_MIN, YEAR_MAX = 1900, 2100

# DID 的处理组必须来自一次外生政策冲击。"国有企业""是否上市"这类 0/1 列在单位内
# 同样恒定，但它们只是个体属性：把它们自动猜成处理组，还会连带编出一个政策实施年份，
# 整篇事件研究与安慰剂检验就都失去意义。因此只有列名带政策语义时才自动映射。
# 与 src/econlab/datasets.py 里的同名常量保持一致。
TREAT_NAME_HINTS = (
    "treat", "policy", "pilot", "reform", "shock", "experiment",
    "intervention", "did_", "政策", "试点", "处理组", "实验组", "干预", "改革", "冲击",
)


def _is_policy_treat(name: str) -> bool:
    low = str(name).strip().lower()
    return any(h in low for h in TREAT_NAME_HINTS)


def _read(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".dta"}:
        df = pd.read_stata(path, convert_categoricals=False)
    elif suffix in {".tsv", ".tab"}:
        df = pd.read_csv(path, sep="\t")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bin"
    if pd.api.types.is_numeric_dtype(series):
        vals = series.dropna()
        if vals.empty:
            return "num"
        uniq = vals.nunique()
        if uniq <= 2:
            return "bin"
        if uniq <= 12 and float(vals.min()).is_integer() and float(vals.max()).is_integer():
            return "cat"
        return "num"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    return "text"


def _profile(df: pd.DataFrame) -> list[dict]:
    out = []
    n = len(df)
    for name in df.columns:
        s = df[name]
        kind = _kind(s)
        vals = s.dropna()
        item = {
            "name": name,
            "kind": kind,
            "n_missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean()) * 100, 1),
            "n_unique": int(vals.nunique()) if not vals.empty else 0,
        }
        if kind in {"num", "bin", "cat"} and not vals.empty:
            item["min"] = float(vals.min())
            item["max"] = float(vals.max())
            item["mean"] = round(float(vals.mean()), 4) if kind == "num" else None
        # 低基数列列出实际取值：文字描述里说「按东中西部划分」，解析器要靠它
        # 判断这是三分类而不是 0/1 或连续变量，并把三个组名回填进表单。
        # 只收文本/分类/低基数列，且限量，避免把高基数列或长文本整列塞进画像。
        if kind in {"bin", "cat", "text"} and item["n_unique"] <= 20 and not vals.empty:
            uniques = list(pd.unique(vals))[:20]
            item["values"] = [str(v) for v in uniques]
        out.append(item)
    return out


def _looks_like_year(name: str, series: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(series):
        return False
    vals = series.dropna()
    if vals.empty:
        return False
    lo, hi = float(vals.min()), float(vals.max())
    if lo < YEAR_MIN or hi > YEAR_MAX:
        return False
    uniq = int(vals.nunique())
    return 2 <= uniq <= 60


def _guess(df: pd.DataFrame, prof: list[dict]) -> dict:
    n = len(df)
    by_name = {p["name"]: p for p in prof}

    time_col = None
    for p in prof:
        if _looks_like_year(p["name"], df[p["name"]]):
            score = 0
            low = p["name"].lower()
            if any(k in low for k in ("year", "yr", "time", "period", "wave", "年份", "年")):
                score += 2
            if score >= 2:
                time_col = p["name"]
                break
            if time_col is None:
                time_col = p["name"]

    # unit id: integer-ish, repeated, far fewer levels than rows
    id_col, best = None, 0.0
    for p in prof:
        if p["name"] == time_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[p["name"]]):
            continue
        uniq = p["n_unique"]
        if uniq < 5 or uniq > n / 1.5:
            continue
        rep = n / max(uniq, 1)
        if rep >= 1.8 and uniq > best:
            id_col, best = p["name"], uniq

    # treatment: binary, constant within unit
    treat_col = None
    stable_binary: list[str] = []
    named_treats: list[str] = []
    if id_col:
        for p in prof:
            if p["name"] in (id_col, time_col) or p["kind"] != "bin":
                continue
            g = df.groupby(id_col)[p["name"]].nunique(dropna=True)
            if float((g <= 1).mean()) >= 0.95:
                stable_binary.append(p["name"])
        named_treats = [c for c in stable_binary if _is_policy_treat(c)]
        # 没有政策语义就留空：宁可让用户手动映射，也不要拿"国有企业"顶上。
        treat_col = named_treats[0] if named_treats else None

    # outcome: continuous numeric, not id/time
    y_col = None
    for p in prof:
        if p["name"] in (id_col, time_col, treat_col):
            continue
        if p["kind"] == "num" and p["n_unique"] > max(10, n * 0.01):
            y_col = p["name"]
            break

    controls = [
        p["name"]
        for p in prof
        if p["name"] not in (id_col, time_col, treat_col, y_col)
        and p["kind"] in ("num", "bin", "cat")
        and p["n_unique"] > 1
    ]
    # a unit label repeated across rows and a year column are not controls
    controls = [c for c in controls if not (id_col and c == id_col)]

    shock_year = None
    if time_col and treat_col:
        years = sorted({int(v) for v in df[time_col].dropna().unique()})
        treated = df[df[treat_col] == 1]
        if not treated.empty and years:
            tyears = sorted({int(v) for v in treated[time_col].dropna().unique()})
            # 只有处理组确实从某一年才开始出现时，政策年才读得出来。标准 DID 里
            # treat 是单位属性、全期都有观测，政策年只能由研究者给出；用年份中位数
            # 兜底等于凭空编一次政策冲击。
            if tyears and len(tyears) < len(years):
                shock_year = tyears[0]

    panel = {"n_units": None, "n_periods": None, "balanced": None, "years": None}
    if id_col:
        panel["n_units"] = int(df[id_col].nunique())
    if time_col:
        yrs = sorted({int(v) for v in df[time_col].dropna().unique()})
        panel["n_periods"] = len(yrs)
        panel["years"] = [yrs[0], yrs[-1]]
        if id_col:
            counts = df.groupby(id_col)[time_col].nunique()
            panel["balanced"] = bool(counts.nunique() == 1)

    return {
        "y": y_col,
        "treat": treat_col,
        "treat_candidates": named_treats,
        "stable_binary": stable_binary,
        "id": id_col,
        "time": time_col,
        "controls": controls,
        "shock_year": shock_year,
        # "inferred" 表示真从数据里读出了断点；旧 meta 没有这个字段，
        # 里头的 shock_year 可能是年份中位数猜的，会在 datasets._public 里作废。
        "shock_year_source": "inferred" if shock_year else "none",
        "panel": panel,
    }


def _preview(df: pd.DataFrame) -> dict:
    head = df.head(MAX_PREVIEW).copy()
    rows = []
    for _, row in head.iterrows():
        cells = []
        for v in row.tolist():
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:.4g}")
            else:
                cells.append(str(v)[:24])
        rows.append(cells)
    return {"columns": list(df.columns), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    path = Path(args.path)
    df = _read(path)
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    # a column that is empty on every row is noise from the CSV writer
    df = df.dropna(axis=1, how="all")

    prof = _profile(df)
    meta = {
        "file": path.name,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": prof,
        "guess": _guess(df, prof),
        "preview": _preview(df),
    }
    Path(args.out).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "n_rows": meta["n_rows"], "n_cols": meta["n_cols"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
