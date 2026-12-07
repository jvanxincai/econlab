"""Synthetic city-level policy panel with a known, heterogeneous, dynamic effect.

The DGP is built so that every table in the paper has something real to say:

* ``treat`` is correlated with the unit fixed effect (``latent = 0.85*a + ...``),
  so pooled OLS is badly biased upward. That is what Table 2 is for.
* the total effect grows with exposure time (``0.12 + 0.025*k`` log points),
  so the event study has a slope rather than a flat line. Table 4 / Figure 1.
* a labour-supply index ``m`` carries 60% of the effect, which gives the
  mechanism table something to decompose. Table 5.
* the effect is scaled by ``f_i`` (urban / education / region), so the
  heterogeneity table splits on real differences. Table 6.
* never-treated units exist, so the event study has a clean control group and
  the permutation test can reshuffle treatment freely. Table 7 / Figure 2.

Parameterisation: ``total_k = ATT_BASE + ATT_SLOPE * k`` is the *total* effect at
exposure year ``k``. It is split into a direct part and a part running through
``m``, so switching the effect off really switches all of it off.

Truth: ``ATT_k = f_i * (ATT_BASE + ATT_SLOPE * k)``, averaged over post years.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SHOCK_YEAR = 2014
YEARS = np.arange(2008, 2020)
N_UNITS = 1200
N_CITIES = 60
ATT_BASE = 0.12
ATT_SLOPE = 0.025
MEDIATOR_SHARE = 0.60
MEDIATOR_COEF = 0.45
SEED = 20240301


def effect_factors(rng: np.random.Generator, n: int) -> tuple[np.ndarray, ...]:
    """Unit-level covariates and the effect multiplier ``f_i``."""
    region = rng.choice([1, 2, 3], size=n, p=[0.42, 0.34, 0.24])  # 1=东部 2=中部 3=西部
    city = np.repeat(np.arange(N_CITIES), n // N_CITIES)
    urban = (rng.random(n) < 0.52).astype(int)
    edu_years = rng.normal(11.5, 2.6, n).clip(6, 19)
    edu_high = (edu_years >= 12).astype(int)
    hhsize_base = rng.normal(3.7, 1.1, n).clip(1, 8)
    migrant_base = (rng.random(n) < 0.28).astype(int)
    weight = np.exp(rng.normal(0, 0.35, n)).clip(0.4, 3.0)

    f = np.ones(n)
    f *= np.where(urban == 1, 1.20, 0.85)
    f *= np.where(edu_high == 1, 1.15, 0.90)
    f *= np.select([region == 1, region == 2], [1.10, 0.95], default=0.85)
    return region, city, urban, edu_years, edu_high, hhsize_base, migrant_base, weight, f


def build(seed: int = SEED, n_units: int = N_UNITS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = YEARS
    n = n_units

    region, city, urban, edu_years, edu_high, hhsize_b, migrant_b, weight, f = effect_factors(rng, n)

    a_unit = rng.normal(0, 1.0, n)                 # unit fixed effect
    x_base = rng.normal(0, 1.0, n)                 # unobserved shifter of selection
    latent = 0.85 * a_unit + 0.55 * x_base + rng.normal(0, 0.8, n)
    treat = (latent > np.median(latent)).astype(int)   # exactly half treated
    city_fe = rng.normal(0, 0.15, N_CITIES)

    frames = []
    for yr in years:
        post = int(yr >= SHOCK_YEAR)
        k = yr - SHOCK_YEAR
        g_t = 0.045 * (yr - 2008) + 0.03 * np.sin((yr - 2008) / 1.7)

        x_age = 38 + 0.9 * (yr - 2008) + rng.normal(0, 3.0, n)
        x_hhsize = (hhsize_b + rng.normal(0, 0.25, n)).clip(1, 8)
        x_migrant = (rng.random(n) < np.where(migrant_b == 1, 0.72, 0.11)).astype(int)

        D = treat * post
        total_k = ATT_BASE + ATT_SLOPE * max(k, 0) if post else 0.0
        direct_k = (1.0 - MEDIATOR_SHARE) * total_k
        psi_k = (MEDIATOR_SHARE * total_k) / MEDIATOR_COEF   # mediator response

        m = 1.0 + f * psi_k * D + 0.15 * x_base + 0.10 * a_unit + rng.normal(0, 0.25, n)

        y = (
            8.0
            + f * direct_k * D
            + MEDIATOR_COEF * m
            + 0.35 * (x_age - 38) / 3.0
            - 0.20 * (edu_years - 11.5) / 2.6
            - 0.12 * (x_hhsize - 3.7)
            + 0.10 * x_migrant
            + 0.55 * a_unit
            + g_t
            + city_fe[city]
            + rng.normal(0, 0.28, n)
        )

        frames.append(
            pd.DataFrame(
                {
                    "id": np.arange(n),
                    "year": yr,
                    "city": city,
                    "region": region,
                    "treat": treat,
                    "post": post,
                    "D": D,
                    "y": y,
                    "m": m,
                    "x_age": x_age,
                    "x_edu": edu_years,
                    "x_hhsize": x_hhsize,
                    "x_migrant": x_migrant,
                    "urban": urban,
                    "edu_high": edu_high,
                    "east": (region == 1).astype(int),
                    "w": weight,
                    "f": f,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)

    # Event-time dummies: never-treated units are zero everywhere, k = -1 is the
    # omitted base period. Built explicitly so coefficient names stay stable.
    for k in range(-6, 6):
        if k == -1:
            continue
        name = f"ES_m{abs(k)}" if k < 0 else f"ES_p{k}"
        df[name] = ((df["treat"] == 1) & ((df["year"] - SHOCK_YEAR) == k)).astype(int)

    return df


def truth(df: pd.DataFrame) -> dict:
    """The realised ATT path, computed on the generated sample (not assumed)."""
    f_unit = df.groupby("id")["f"].first()
    treat_unit = df.groupby("id")["treat"].first()
    path = {}
    for k in range(6):
        total = ATT_BASE + ATT_SLOPE * k
        path[f"p{k}"] = float(total * f_unit[treat_unit == 1].mean())
    mean_att = float(np.mean(list(path.values())))
    return {
        "design": "single 2014 shock, 50% never-treated units",
        "att_path": path,
        "att_mean": mean_att,
        "mediator_share": MEDIATOR_SHARE,
        "f_mean_treated": float(f_unit[treat_unit == 1].mean()),
        "n_units": int(df["id"].nunique()),
        "n_years": int(df["year"].nunique()),
        "n_obs": int(len(df)),
        "seed": SEED,
    }


if __name__ == "__main__":
    # default: the fixture paths; a run can redirect both via env so that every run
    # keeps its own copy of the panel it was actually estimated on
    out = Path(os.environ.get("ECONLAB_PANEL") or (ROOT / "data" / "panel.csv"))
    truth_path = Path(os.environ.get("ECONLAB_TRUTH") or (ROOT / "truth.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(out, index=False, float_format="%.6f")
    info = truth(df)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote {out} rows={len(df)} units={df.id.nunique()} years={df.year.nunique()} "
        f"cities={df.city.nunique()} treated_share={df.groupby('id')['treat'].first().mean():.2f}"
    )
    print(f"true ATT path: { {k: round(v, 4) for k, v in info['att_path'].items()} } mean={info['att_mean']:.4f}")
