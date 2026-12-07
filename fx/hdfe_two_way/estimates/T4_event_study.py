"""T4 事件研究：以 k=-1 为基期的动态效应。

The event dummies are explicit columns (``ES_m6`` ... ``ES_p5``) rather than
``i(rel, ref=-1)`` so that coefficient names are stable across pyfixest
versions -- a protocol that says "the k=0 coefficient" must not silently bind to
a different row after a library upgrade.
"""

from __future__ import annotations

from .common import CONTROLS, TableSkipped, fit, load_panel, require

WINDOW = [-6, -5, -4, -3, -2, 0, 1, 2, 3, 4, 5]


def es_name(k: int) -> str:
    return f"ES_m{abs(k)}" if k < 0 else f"ES_p{k}"


def main() -> None:
    df = load_panel()
    require(df, "y", "id", "year")
    # keep only leads/lags the panel actually has; an all-zero dummy is collinear
    window = [k for k in WINDOW if es_name(k) in df.columns]
    if 0 not in window:
        raise TableSkipped("缺少按政策年生成的事件虚拟变量（prepare 阶段未生成 ES_* 列）")
    rhs = " + ".join(es_name(k) for k in window)  # k = -1 omitted, it is the base
    ctrl_part = f" + {' + '.join(CONTROLS)}" if CONTROLS else ""

    fit("T4_c1", df, "y", rhs, "id + year", {"CRV1": "id"}, term_ids=("event",), spec_id="c1")
    fit(
        "T4_c2",
        df,
        "y",
        f"{rhs}{ctrl_part}",
        "id + year",
        {"CRV1": "id"},
        term_ids=("event",),
        spec_id="c2",
    )
    print(f"[T4] event window {window[0]}..{window[-1]}, base k=-1")


if __name__ == "__main__":
    main()
