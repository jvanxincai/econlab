"""Duck-typed extraction of coefficients from the estimation libraries we support.

The whole point of this module: never parse a ``summary()`` string. Model objects
carry the numbers; we read them as attributes and normalise to plain Python types.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Extracted:
    kind: str
    names: list[str]
    coef: dict[str, float]
    se: dict[str, float]
    p: dict[str, float]
    lo: dict[str, float]
    hi: dict[str, float]
    n: int | None = None
    n_clusters: int | None = None
    r2_within: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def row(self, name: str) -> dict[str, float | None]:
        return {
            "coef": _f(self.coef.get(name)),
            "se": _f(self.se.get(name)),
            "t": _t(self.coef.get(name), self.se.get(name)),
            "p": _f(self.p.get(name)),
            "ci_lo": _f(self.lo.get(name)),
            "ci_hi": _f(self.hi.get(name)),
        }


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, 10)


def _t(coef, se) -> float | None:
    c, s = _f(coef), _f(se)
    if c is None or s in (None, 0.0):
        return None
    return round(c / s, 6)


def kind_of(model: Any) -> str:
    if hasattr(model, "coef") and callable(getattr(model, "coef")) and hasattr(model, "se"):
        return "pyfixest"
    if hasattr(model, "params") and hasattr(model, "bse"):
        return "statsmodels"
    if hasattr(model, "params") and hasattr(model, "std_errors"):
        return "linearmodels"
    if hasattr(model, "coef") and hasattr(model, "se") and hasattr(model, "ci"):
        return "rdrobust"
    raise TypeError(f"unsupported model object: {type(model).__name__}")


def _series_to_dict(series) -> dict[str, float]:
    try:
        items = series.items() if hasattr(series, "items") else enumerate(series)
        return {str(k): v for k, v in items}
    except Exception:
        return {}


def _confint(model, names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    try:
        ci = model.conf_int()
    except Exception:
        return lo, hi
    try:
        if hasattr(ci, "columns") and len(ci.columns) >= 2:
            cols = list(ci.columns)
            for name in names:
                if name in ci.index:
                    lo[name] = ci.loc[name, cols[0]]
                    hi[name] = ci.loc[name, cols[-1]]
        else:
            for i, name in enumerate(names):
                row = ci[i]
                lo[name], hi[name] = row[0], row[1]
    except Exception:
        pass
    return lo, hi


def _pyfixest_ci(model, names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """pyfixest keeps conf ints in ``_conf_int`` as [coef, lo, hi] x terms."""
    import numpy as np  # local import: this module must import without the analysis venv

    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    ci = getattr(model, "_conf_int", None)
    if ci is not None and len(names):
        try:
            arr = np.asarray(ci, dtype=float)
            if arr.ndim == 2 and arr.shape[0] == 3 and arr.shape[1] == len(names):
                for i, n in enumerate(names):
                    lo[n], hi[n] = float(arr[1, i]), float(arr[2, i])
                return lo, hi
            if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] == len(names):
                for i, n in enumerate(names):
                    lo[n], hi[n] = float(arr[i, -2]), float(arr[i, -1])
                return lo, hi
        except Exception:
            pass
    try:
        tidy = model.tidy()
        ci_cols = [c for c in tidy.columns if "%" in str(c)]
        if len(ci_cols) >= 2:
            for n in names:
                if n in tidy.index:
                    lo[n] = float(tidy.loc[n, ci_cols[0]])
                    hi[n] = float(tidy.loc[n, ci_cols[-1]])
    except Exception:
        pass
    return lo, hi


def _cluster_count(value) -> int | None:
    """pyfixest reports ``_G`` as a list with one entry per fixed-effect dim."""
    if value is None:
        return None
    try:
        if isinstance(value, (list, tuple)):
            vals = [int(v) for v in value if v is not None]
            return vals[0] if vals else None
        return int(value)
    except Exception:
        return None


def _safe_attr(obj, *names, default=None):
    for n in names:
        if hasattr(obj, n):
            try:
                v = getattr(obj, n)
                if callable(v):
                    v = v()
                return v
            except Exception:
                continue
    return default


def _sanitise_ci(coefs: dict[str, float], ses: dict[str, float],
                 lo: dict[str, float], hi: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """置信区间必须包住点估计；不包住就退回正态近似。

    pyfixest 的 ``_conf_int`` 在无固定效应、只有稳健标准误的设定下形状不同，直接按
    [coef, lo, hi] 读会拿到一个比点估计还大的"下界"。图里画出来是负的误差棒，
    matplotlib 直接抛 ValueError。与其让整篇论文因为一张图失败，不如在这里兜住。
    """
    out_lo: dict[str, float] = {}
    out_hi: dict[str, float] = {}
    for name, c in coefs.items():
        if c is None:
            continue
        low, high = lo.get(name), hi.get(name)
        if low is not None and high is not None and low <= c <= high:
            out_lo[name], out_hi[name] = low, high
            continue
        se = ses.get(name)
        if se is None:
            continue
        out_lo[name], out_hi[name] = c - 1.96 * se, c + 1.96 * se
    return out_lo, out_hi


def extract(model: Any) -> Extracted:
    kind = kind_of(model)

    if kind == "pyfixest":
        coefs = _series_to_dict(model.coef())
        ses = _series_to_dict(model.se())
        pvals = _series_to_dict(model.pvalue()) if hasattr(model, "pvalue") else {}
        names = list(coefs)
        lo, hi = _pyfixest_ci(model, names)
        lo, hi = _sanitise_ci(coefs, ses, lo, hi)
        n = _safe_attr(model, "_N", "nobs", default=None)
        r2w = _safe_attr(model, "_r2_within", default=None)
        n_clusters = _cluster_count(_safe_attr(model, "_G", "_n_clusters", default=None))
        return Extracted("pyfixest", names, coefs, ses, pvals, lo, hi, int(n) if n else None, n_clusters, r2w)

    if kind == "statsmodels":
        coefs = dict(model.params)
        ses = dict(model.bse)
        pvals = dict(model.pvalues)
        names = [str(x) for x in model.params.index]
        lo, hi = _confint(model, names)
        lo, hi = _sanitise_ci(coefs, ses, lo, hi)
        n = _safe_attr(model, "nobs", default=None)
        r2w = _safe_attr(model, "rsquared_within", "rsquared", default=None)
        return Extracted("statsmodels", names, coefs, ses, pvals, lo, hi, int(n) if n else None, None, r2w)

    if kind == "linearmodels":
        coefs = dict(model.params)
        ses = dict(model.std_errors)
        pvals = dict(model.pvalues)
        names = [str(x) for x in model.params.index]
        ci = model.conf_int()
        lo = {str(i): ci.loc[i].iloc[0] for i in ci.index}
        hi = {str(i): ci.loc[i].iloc[-1] for i in ci.index}
        n = _safe_attr(model, "nobs", default=None)
        return Extracted("linearmodels", names, coefs, ses, pvals, lo, hi, int(n) if n else None, None, None)

    if kind == "rdrobust":
        coef = float(model.coef.iloc[0, 0] if hasattr(model.coef, "iloc") else model.coef[0])
        se = float(model.se.iloc[0, 0] if hasattr(model.se, "iloc") else model.se[0])
        p = float(model.pv.iloc[0, 0] if hasattr(model.pv, "iloc") else model.pv[0])
        ci = model.ci
        lo = float(ci.iloc[0, 0])
        hi = float(ci.iloc[0, 1])
        name = "rd_effect"
        return Extracted("rdrobust", [name], {name: coef}, {name: se}, {name: p}, {name: lo}, {name: hi})

    raise TypeError(f"unsupported model object: {type(model).__name__}")
