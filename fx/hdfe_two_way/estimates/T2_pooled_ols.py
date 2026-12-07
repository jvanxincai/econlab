"""T2 混合 OLS：不加个体固定效应时的偏误有多大。

This table exists to make one point numerically: ``treat`` is not randomly
assigned, and the pooled estimator absorbs the permanent level difference
between treated and control units into the treatment coefficient.
"""

from __future__ import annotations

from .common import CONTROLS, fit, load_panel, require


def main() -> None:
    df = load_panel()
    require(df, "y", "D", "treat")
    ctrl = " + ".join(CONTROLS)
    ctrl_part = f" + {ctrl}" if ctrl else ""

    fit("T2_c1", df, "y", "D", "", "HC1", term_ids=("did",), spec_id="c1")
    if ctrl:
        fit("T2_c2", df, "y", f"D{ctrl_part}", "", "HC1", term_ids=("did",), spec_id="c2")
    fit("T2_c3", df, "y", f"D{ctrl_part}", "year", "HC1", term_ids=("did",), spec_id="c3")
    if "region" in df.columns:
        fit(
            "T2_c4",
            df,
            "y",
            f"D{ctrl_part}",
            "year + region",
            "HC1",
            term_ids=("did",),
            spec_id="c4",
        )
    print("[T2] pooled OLS, no unit fixed effects")


if __name__ == "__main__":
    main()
