"""T7 稳健性：聚类层级、双向聚类、缩尾、地区趋势、加权。

Every column changes exactly one thing relative to the baseline in T3 c2, so the
stability of the coefficient across the row is informative rather than decorative.
Columns whose inputs the panel does not have are skipped rather than faked.
"""

from __future__ import annotations

from .common import fit, load_panel, regressors, require


def winsorize(df, cols, p=0.01):
    out = df.copy()
    for c in cols:
        lo, hi = out[c].quantile(p), out[c].quantile(1 - p)
        out[c] = out[c].clip(lo, hi)
    return out


def main() -> None:
    df = load_panel()
    require(df, "y", "D", "id", "year")
    from .common import CONTROLS

    ctrl_part = f" + {' + '.join(CONTROLS)}" if CONTROLS else ""
    base_rhs = f"D{ctrl_part}"
    terms = regressors()

    fit("T7_c1", df, "y", base_rhs, "id + year", {"CRV1": "id"}, term_ids=terms, spec_id="c1")

    cluster = "city" if "city" in df.columns else ("region" if "region" in df.columns else None)
    if cluster:
        fit("T7_c2", df, "y", base_rhs, "id + year", {"CRV1": cluster}, term_ids=terms, spec_id="c2")

    fit(
        "T7_c3",
        df,
        "y",
        base_rhs,
        "id + year",
        {"CRV1": "id", "CRV3": "year"},
        term_ids=terms,
        spec_id="c3",
    )

    wins_cols = [c for c in ("y", "m") if c in df.columns]
    fit(
        "T7_c4",
        winsorize(df, wins_cols),
        "y",
        base_rhs,
        "id + year",
        {"CRV1": "id"},
        term_ids=terms,
        spec_id="c4",
    )

    if {"region2", "region3"} <= set(df.columns):
        fit(
            "T7_c5",
            df,
            "y",
            f"{base_rhs} + region2:trend + region3:trend",
            "id + year",
            {"CRV1": "id"},
            term_ids=terms,
            spec_id="c5",
        )

    if "w" in df.columns:
        fit(
            "T7_c6",
            df,
            "y",
            base_rhs,
            "id + year",
            {"CRV1": "id"},
            term_ids=terms,
            spec_id="c6",
            weights="w",
        )
    print("[T7] robustness columns done")


if __name__ == "__main__":
    main()
