"""Turn an uploaded dataset + the user's column mapping into the canonical panel.

The analysis scripts speak one dialect: ``y``, ``D``, ``treat``, ``post``, ``id``,
``year``, ``m``, ``w``, ``region``, ``urban``, ``edu_high``, ``east`` and any
number of ``x_*`` controls. A user's CSV speaks whatever it speaks. This script is
the only place that translates, so every estimate downstream can pretend the data
arrived in canonical form.

Column roles that are missing are *not* invented: the panel simply lacks them, and
the tables that need them are skipped later with a stated reason. The two
exceptions are weight (none given means uniform weight, which is exactly ``w=1``)
and the treatment indicator, which is derivable from ``treat × post``.

    python scripts/prepare_panel.py --dataset data/uploads/xxx.csv \
        --mapping mapping.json --policy-year 2014 --out runs/<id>/data/panel.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OPTIONAL = ("m", "region", "urban", "edu_high", "east", "w")
REQUIRED = ("y", "id", "year")
ALIASES = {
    "m": ("m", "mediator"),
    "year": ("year", "time"),
    "did": ("did", "D"),
    "w": ("w", "weight"),
    "cluster": ("cluster", "group"),
}


def read_any(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".dta":
        df = pd.read_stata(path, convert_categoricals=False)
    elif suffix in {".tsv", ".tab"}:
        df = pd.read_csv(path, sep="\t")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]


def _to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def build(df: pd.DataFrame, mapping: dict, policy_year: int) -> tuple[pd.DataFrame, dict]:
    """Return the canonical panel and a note dict describing what had to be derived."""
    notes: list[str] = []
    out = pd.DataFrame(index=df.index)

    def take(role: str, required: bool = False) -> pd.Series | None:
        for key in ALIASES.get(role, (role,)):
            col = mapping.get(key)
            if col and col in df.columns:
                return df[col]
        if required:
            raise ValueError(f"缺少必需列映射：{role}")
        return None

    out["y"] = _to_numeric(take("y", True))
    out["id"] = take("id", True).astype(str).str.strip()
    year = _to_numeric(take("year", True))
    out["year"] = year.round().astype("Int64")

    treat = take("treat")
    did = take("did")
    if did is not None:
        out["D"] = _to_numeric(did).fillna(0.0)
        if treat is not None:
            out["treat"] = _to_numeric(treat).fillna(0.0)
        else:
            out["treat"] = out.groupby("id")["D"].transform("max").fillna(0.0)
            notes.append("由 D 反推 treat（取每个单位在样本期内的最大值）")
        out["post"] = (out["year"] >= policy_year).astype(float)
    elif treat is not None:
        out["treat"] = _to_numeric(treat).fillna(0.0)
        out["post"] = (out["year"] >= policy_year).astype(float)
        out["D"] = out["treat"] * out["post"]
        notes.append(f"由 treat × post 构造 D，post = 年份 ≥ {policy_year}")
    else:
        raise ValueError("需要 treat 列，或直接映射 D 列")

    for role in OPTIONAL:
        series = take(role)
        if series is None:
            continue
        out[role] = _to_numeric(series) if role != "region" else _to_numeric(series).fillna(1.0)

    if "w" not in out.columns:
        out["w"] = 1.0
        notes.append("未提供权重，按等权重处理（w = 1）")

    controls = [c for c in (mapping.get("controls") or []) if c in df.columns]
    for i, col in enumerate(controls, start=1):
        out[f"x_{i}"] = _to_numeric(df[col])
    if controls:
        notes.append("控制变量重命名为 x_1…x_%d，对应原列：%s" % (len(controls), "、".join(controls)))

    # a cluster column for the "city-level clustering" robustness column
    cluster = mapping.get("cluster")
    if cluster and cluster in df.columns:
        out["city"] = df[cluster].astype(str)
    elif "region" in out.columns:
        out["city"] = out["region"].astype(str)

    # event-study dummies in the canonical naming the estimate scripts expect.
    # They are *treatment × relative-year*, not bare year dummies: bare ones are
    # collinear with the year fixed effects.
    rel = out["year"] - policy_year
    made = []
    for k in range(-6, 6):
        if k == -1:
            continue
        if not ((rel == k).any()):
            continue
        name = f"ES_m{abs(k)}" if k < 0 else f"ES_p{k}"
        out[name] = out["treat"] * (rel == k).astype(float)
        made.append(name)
    if made:
        notes.append(f"按政策年 {policy_year} 生成事件研究虚拟变量：{made[0]} … {made[-1]}")

    out = out.dropna(subset=["y", "id", "year", "D"])
    out["year"] = out["year"].astype(int)
    out = out.sort_values(["id", "year"]).reset_index(drop=True)

    if "region" in out.columns:
        codes = {v: i + 1 for i, v in enumerate(sorted(out["region"].dropna().unique()))}
        out["region"] = out["region"].map(codes).fillna(1).astype(int)
        if len(codes) < 2:
            out = out.drop(columns=["region"])
            notes.append("地区只有一类，地区趋势列将被跳过")

    balanced = bool(out.groupby("id")["year"].nunique().nunique() == 1)
    info = {
        "mapping": {k: v for k, v in mapping.items() if v},
        "n_obs": int(len(out)),
        "n_units": int(out["id"].nunique()),
        "n_years": int(out["year"].nunique()),
        "year_min": int(out["year"].min()),
        "year_max": int(out["year"].max()),
        "balanced": balanced,
        "columns": [c for c in out.columns],
        "notes": notes,
        "treated_share": float(out.groupby("id")["treat"].max().mean()),
    }
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mapping", required=True, help="JSON file or inline JSON")
    ap.add_argument("--policy-year", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", default=None)
    args = ap.parse_args()

    mapping_path = Path(args.mapping)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8") if mapping_path.exists() else args.mapping)
    df = read_any(Path(args.dataset))
    panel, info = build(df, mapping, args.policy_year)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, index=False)
    text = json.dumps(info, ensure_ascii=False)
    if args.info:
        Path(args.info).write_text(text, encoding="utf-8")
    print(f"[prepare] {len(panel)} 行 × {panel.shape[1]} 列 -> {out}")
    print(f"[prepare] {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
