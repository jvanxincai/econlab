"""T6 异质性：六个独立子样本，规格与基准回归完全一致。"""

from __future__ import annotations

from .common import fit, load_panel, regressors, require

GROUPS = [
    ("c1", "城镇", "urban == 1"),
    ("c2", "农村", "urban == 0"),
    ("c3", "高教育", "edu_high == 1"),
    ("c4", "低教育", "edu_high == 0"),
    ("c5", "东部", "east == 1"),
    ("c6", "中西部", "east == 0"),
]


def main() -> None:
    df = load_panel()
    require(df, "y", "D", "id", "year", "urban", "edu_high", "east")
    from .common import CONTROLS

    ctrl_part = f" + {' + '.join(CONTROLS)}" if CONTROLS else ""
    terms = regressors()
    for col_id, label, expr in GROUPS:
        sub = df.query(expr)
        if sub.empty or sub["id"].nunique() < 3:
            print(f"[T6] {col_id} {label}: 子样本为空，跳过")
            continue
        fit(
            f"T6_{col_id}",
            sub,
            "y",
            f"D{ctrl_part}",
            "id + year",
            {"CRV1": "id"},
            term_ids=terms,
            spec_id=col_id,
            extra={"sample": expr, "n_units": int(sub["id"].nunique())},
        )
        print(f"[T6] {col_id} {label}: N={len(sub)}")
    print("[T6] subsamples done")


if __name__ == "__main__":
    main()
