"""T5 机制检验：政策 → 劳动供给 → 收入 的三步分解。"""

from __future__ import annotations

from .common import fit, load_panel, regressors, require



def main() -> None:
    df = load_panel()
    require(df, "y", "m", "D", "id", "year")
    from .common import CONTROLS

    ctrl_part = f" + {' + '.join(CONTROLS)}" if CONTROLS else ""
    TERMS = regressors()

    fit("T5_c1", df, "y", f"D{ctrl_part}", "id + year", {"CRV1": "id"}, term_ids=TERMS, spec_id="c1")
    fit("T5_c2", df, "m", f"D{ctrl_part}", "id + year", {"CRV1": "id"}, term_ids=TERMS, spec_id="c2")
    fit(
        "T5_c3",
        df,
        "y",
        f"D + m{ctrl_part}",
        "id + year",
        {"CRV1": "id"},
        term_ids=regressors("m"),
        spec_id="c3",
    )
    print("[T5] 3 columns: total, first stage, conditional")


if __name__ == "__main__":
    main()
