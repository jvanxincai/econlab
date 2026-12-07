"""T1 描述性统计：均值、标准差、分组差值与聚类 t 值。

The group difference and its t-statistic come from a regression of each variable
on the treatment dummy with cluster-robust standard errors, so the reported
"difference" is exactly the coefficient a reader would get if they replicated it.
"""

from __future__ import annotations

import numpy as np
import pyfixest as pf

from econlab.sdk import emit_table

from .common import data_hash, load_panel, require

LABELS = {
    "y": "收入对数",
    "m": "劳动供给指数",
    "x_age": "年龄",
    "x_edu": "受教育年限",
    "x_hhsize": "家庭规模",
    "x_migrant": "外出务工",
    "urban": "城镇样本",
    "edu_high": "高中及以上",
    "east": "东部地区",
    "w": "人口权重",
}
ORDER = ["y", "m", "x_age", "x_edu", "x_hhsize", "x_migrant", "urban", "edu_high", "w"]


def _variables(df) -> list[tuple[str, str]]:
    """The fixture's rows first, in the order the prose assumes, then anything else."""
    out = [(c, LABELS[c]) for c in ORDER if c in df.columns]
    extra = [
        c
        for c in df.columns
        if c.startswith("x_") and c not in dict(out) and c not in {v for _, v in out}
    ]
    seen = {c for c, _ in out}
    for c in extra:
        if c not in seen:
            out.append((c, f"控制变量 {c.split('_', 1)[1]}"))
    return out


def main() -> None:
    df = load_panel()
    require(df, "y", "treat", "id")
    rows = []
    for var, label in _variables(df):
        sub = df[[var, "treat", "id"]].dropna()
        t_model = pf.feols(f"{var} ~ treat", data=sub, vcov={"CRV1": "id"})
        coef = float(t_model.coef()["treat"])
        se = float(t_model.se()["treat"])
        rows.append(
            {
                "var": label,
                "code": var,
                "mean": float(sub[var].mean()),
                "sd": float(sub[var].std()),
                "mean_treat": float(sub.loc[sub.treat == 1, var].mean()),
                "mean_ctrl": float(sub.loc[sub.treat == 0, var].mean()),
                "diff": coef,
                "t": coef / se if se else None,
                "n": int(len(sub)),
            }
        )

    emit_table(
        "T1",
        rows,
        columns=["var", "mean", "sd", "mean_treat", "mean_ctrl", "diff", "t"],
        caption="描述性统计",
    )
    rho = None
    if {"y", "m"} <= set(df.columns):
        rho = float(df.groupby("year")[["y", "m"]].mean().corr().iloc[0, 1])
    rho_txt = f"{rho:.3f}" if rho is not None else "n/a"
    print(f"[T1] {len(rows)} variables, n={len(df)}, data_hash={data_hash()}, corr(y,m)={rho_txt}")


if __name__ == "__main__":
    main()
