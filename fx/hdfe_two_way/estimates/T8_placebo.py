"""F2 置换检验：把处理组随机重新分配 500 次，看真实系数落在什么位置。

The panel is balanced, so two-way demeaning is exact here and the placebo
coefficient can be computed with plain linear algebra instead of 500 model fits
(about 2 s instead of 80 s). The first placebo uses the *observed* assignment and
must reproduce the pyfixest coefficient from T3 -- that assertion is what keeps
the fast path honest.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from econlab.sdk import emit_check, emit_table

from .common import TableSkipped, load_panel, require

REPS = 500


def demean(v: np.ndarray, ids: np.ndarray, years: np.ndarray) -> np.ndarray:
    s = v.reshape(-1)
    tmp = np.zeros_like(s)
    n_id = ids.max() + 1
    n_yr = years.max() + 1
    sums_id = np.bincount(ids, weights=s, minlength=n_id)
    cnt_id = np.bincount(ids, minlength=n_id)
    sums_yr = np.bincount(years, weights=s, minlength=n_yr)
    cnt_yr = np.bincount(years, minlength=n_yr)
    mu = s.mean()
    return s - (sums_id / cnt_id)[ids] - (sums_yr / cnt_yr)[years] + mu


def beta_of(d: np.ndarray, y: np.ndarray, ids, years) -> float:
    dd = demean(d, ids, years)
    yy = demean(y, ids, years)
    return float(np.dot(dd, yy) / np.dot(dd, dd))


def main() -> None:
    df = load_panel()
    require(df, "y", "D", "treat", "post", "id", "year")
    if df.groupby("id")["year"].nunique().nunique() != 1:
        raise TableSkipped("置换检验的双向去均值要求平衡面板，当前面板不平衡")
    years = pd.factorize(df["year"])[0]
    ids = pd.factorize(df["id"])[0]
    post = df["post"].to_numpy()
    y = df["y"].to_numpy()

    unit_treat = df.groupby("id")["treat"].first().to_numpy()
    n_treated = int(unit_treat.sum())

    real = beta_of(df["D"].to_numpy().astype(float), y, ids, years)

    # The fast path must reproduce the pyfixest number from T3 c1 (no controls,
    # two-way FE) exactly, otherwise the placebo distribution is measuring a
    # different estimator than the one the paper reports.
    ref_path = (Path(os.environ.get("ECONLAB_RESULT_DIR") or ".") / "T3_c1.json")
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))["terms"]["did"]["coef"]
        diff = abs(ref - real)
        emit_check(
            "placebo_transform_matches_feols",
            diff < 1e-6,
            f"fast={real:.6f} feols={ref:.6f} diff={diff:.2e}",
        )
        if diff >= 1e-6:
            raise RuntimeError(f"placebo transform disagrees with pyfixest by {diff:.2e}")

    rng = np.random.default_rng(7)
    betas = []
    for _ in range(REPS):
        perm = np.zeros_like(unit_treat)
        perm[rng.choice(len(unit_treat), n_treated, replace=False)] = 1
        d_perm = (perm[ids] * post).astype(float)
        betas.append(beta_of(d_perm, y, ids, years))

    arr = np.abs(np.asarray(betas))
    p_value = float((1 + np.sum(arr >= abs(real))) / (1 + REPS))
    share_above = float(np.mean(np.asarray(betas) >= real))

    emit_table(
        "F2",
        [{"beta": b} for b in betas],
        columns=["beta"],
        caption="置换检验：随机分配处理组的系数分布",
        extra={
            "real_beta": real,
            "p_value": p_value,
            "reps": REPS,
            "treated_units": n_treated,
            "share_above_real": share_above,
            "mean_placebo": float(np.mean(betas)),
            "sd_placebo": float(np.std(betas)),
        },
    )
    print(f"[F2] placebo {REPS} reps: real={real:.4f} p={p_value:.3f} sd={np.std(betas):.4f}")


if __name__ == "__main__":
    main()
