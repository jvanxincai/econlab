"""Shared plumbing for the per-table estimate scripts.

One table, one script, one ``results/<table_id>.json``. Everything that varies
across columns (formula, vcov, fixed effects, sample, weights) is passed in
explicitly and recorded in the result fingerprint, so a number in the PDF can
always be traced back to the exact specification that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyfixest as pf

from econlab.sdk import emit_estimate

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol.golden.json").read_text(encoding="utf-8"))

# Mutated in place by load_panel() so that a table script importing this name sees
# the controls of *this* panel rather than the fixture's four.
CONTROLS: list[str] = ["x_age", "x_edu", "x_hhsize", "x_migrant"]
CONTROL_TERMS: list[str] = list(CONTROLS)

_TERMS = {t["term_id"]: t for t in PROTOCOL["terms"]}
_DATA_HASH: str | None = None


class TableSkipped(Exception):
    """Raised when the panel cannot support a table; the runner records the reason."""


def panel_path() -> Path:
    override = os.environ.get("ECONLAB_PANEL")
    return Path(override) if override else ROOT / "data" / "panel.csv"


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(panel_path())
    df["trend"] = df["year"] - df["year"].min()
    if "region" in df.columns:
        df["region2"] = (df["region"] == 2).astype(int)
        df["region3"] = (df["region"] == 3).astype(int)
    CONTROLS[:] = [c for c in df.columns if c.startswith("x_")]
    CONTROL_TERMS[:] = list(CONTROLS)
    return df


def require(df: pd.DataFrame, *cols: str) -> None:
    missing = [c for c in cols if c not in df.columns or df[c].isna().all()]
    if missing:
        raise TableSkipped("缺少字段 " + "、".join(missing))


def regressors(*extra: str) -> tuple[str, ...]:
    """``did`` plus whatever controls this panel actually has, plus extras."""
    return ("did",) + tuple(extra) + tuple(CONTROLS)


def data_hash() -> str:
    global _DATA_HASH
    if _DATA_HASH is None:
        blob = panel_path().read_bytes()
        _DATA_HASH = hashlib.sha256(blob).hexdigest()[:16]
    return _DATA_HASH


def terms(*term_ids: str) -> list[dict]:
    """Protocol terms where known, synthetic descriptors for user-mapped controls."""
    out = []
    for t in term_ids:
        spec = _TERMS.get(t) or {
            "term_id": t,
            "label_zh": t,
            "role": "control",
            "match": {"exact": t},
        }
        out.append(spec)
    return out


def _vcov_pair(vcov):
    return vcov


def fit(
    table_id: str,
    df: pd.DataFrame,
    dv: str,
    rhs: str,
    fe: str,
    vcov,
    *,
    term_ids: tuple[str, ...],
    spec_id: str,
    weights: str | None = None,
    n_clusters: int | None = None,
    extra: dict | None = None,
):
    """Fit one column and hand it to the SDK."""
    fml = f"{dv} ~ {rhs}" + (f" | {fe}" if fe else "")
    kwargs = {"data": df, "vcov": vcov}
    if weights:
        kwargs["weights"] = weights
    model = pf.feols(fml, **kwargs)

    payload = {
        "formula": fml,
        "vcov": vcov if isinstance(vcov, str) else json.dumps(vcov, sort_keys=True),
        "fe": fe.split(" + ") if fe else [],
        "weights": weights,
        "dropped_vars": list(getattr(model, "_collin_vars", []) or []),
        "data_hash": data_hash(),
        **(extra or {}),
    }
    return emit_estimate(
        table_id,
        model,
        terms(*term_ids),
        spec_id=spec_id,
        n_clusters=n_clusters if n_clusters is not None else None,
        extra=payload,
    )


def n_clusters_of(model) -> int | None:
    g = getattr(model, "_G", None)
    if isinstance(g, (list, tuple)):
        vals = [int(v) for v in g if v is not None]
        return vals[0] if vals else None
    try:
        return int(g)
    except Exception:
        return None
