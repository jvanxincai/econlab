"""T3 基准回归：双向固定效应，逐列加入控制变量、地区×年份效应与权重。"""

from __future__ import annotations

from .common import fit, load_panel, regressors, require


def main() -> None:
    df = load_panel()
    require(df, "y", "D", "id", "year")
    from .common import CONTROLS

    ctrl_part = f" + {' + '.join(CONTROLS)}" if CONTROLS else ""
    terms = regressors()

    fit("T3_c1", df, "y", "D", "id + year", {"CRV1": "id"}, term_ids=("did",), spec_id="c1")
    if CONTROLS:
        fit("T3_c2", df, "y", f"D{ctrl_part}", "id + year", {"CRV1": "id"}, term_ids=terms, spec_id="c2")
    if "region" in df.columns:
        fit(
            "T3_c3",
            df,
            "y",
            f"D{ctrl_part}",
            "id + year + region^year",
            {"CRV1": "id"},
            term_ids=terms,
            spec_id="c3",
        )
    if "w" in df.columns:
        fit(
            "T3_c4",
            df,
            "y",
            f"D{ctrl_part}",
            "id + year",
            {"CRV1": "id"},
            term_ids=terms,
            spec_id="c4",
            weights="w",
        )
    print("[T3] two-way FE baseline")


if __name__ == "__main__":
    main()
