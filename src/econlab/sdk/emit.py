"""The only sanctioned way for a generated script to hand results back.

Generated analysis code imports :func:`emit_estimate` and calls it on the fitted
model object. That single call is what makes the numbers traceable: the model is
inspected in memory, terms are resolved against the real coefficient index, and a
schema-shaped JSON is written atomically. Nothing downstream ever parses stdout.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import modelinfo
from .terms import TermAmbiguous, TermNotFound, TermSpec, expand_families, resolve_terms, summarise

EXIT_SPEC_REQUEST = 3


class SpecRequested(SystemExit):
    """Raised when the script needs a protocol change that only a human may approve."""

    def __init__(self, table_id: str, reason: str) -> None:
        super().__init__(EXIT_SPEC_REQUEST)
        self.table_id = table_id
        self.reason = reason


def result_dir() -> Path:
    d = Path(os.environ.get("ECONLAB_RESULT_DIR") or (Path.cwd() / "results"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _clean(obj):
    """Strip NaN/inf so the JSON stays strictly parseable by any reader."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    return obj


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _at_reporting_precision(obj):
    """Round floats to 10 significant digits before hashing.

    pyfixest's within-R2 is a parallel reduction: two runs of the identical
    specification can differ in the last mantissa bit (``0.06547256128932877``
    vs ``...866``). Hashing the raw float would make the reproducibility gate
    fail for a reason that has nothing to do with the science. Ten significant
    digits is far beyond the three the paper reports, and far below the noise.
    """
    if isinstance(obj, dict):
        return {k: _at_reporting_precision(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_at_reporting_precision(v) for v in obj]
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return float(f"{obj:.10g}")
    return obj


def content_hash(payload: dict) -> str:
    """Stable hash of the scientific content.

    ``created_at`` is excluded so re-running an identical script produces an
    identical hash -- that is the anchor the reproducibility gate compares.
    """
    body = {k: v for k, v in payload.items() if k != "created_at" and not k.startswith("_")}
    body = _at_reporting_precision(body)
    return _sha(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _env_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for mod in ("pandas", "numpy", "statsmodels", "pyfixest", "linearmodels", "rdrobust"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            continue
    out["python"] = sys.version.split()[0]
    return out


def emit_estimate(
    table_id: str,
    model: Any,
    terms: list[dict] | None = None,
    *,
    n: int | None = None,
    n_clusters: int | None = None,
    spec_id: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Extract coefficients, resolve protocol terms, write ``results/<table_id>.json``."""
    extracted = modelinfo.extract(model)
    specs = expand_families(extracted.names, [TermSpec.from_dict(t) for t in (terms or [])])
    try:
        resolved = resolve_terms(extracted.names, specs)
    except (TermNotFound, TermAmbiguous) as exc:
        raise RuntimeError(f"TERM_RESOLUTION_FAILED: {exc}") from exc

    rows = summarise(extracted, resolved)
    payload = {
        "schema_version": "1.0",
        "table_id": table_id,
        "spec_id": spec_id,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "sdk",
        "estimator": extracted.kind,
        "n": n if n is not None else extracted.n,
        "n_clusters": n_clusters if n_clusters is not None else extracted.n_clusters,
        "r2_within": extracted.r2_within,
        "terms": rows,
        "all_coefficients": {
            name: extracted.row(name) for name in extracted.names
        },
        "fingerprint": {
            "env": _env_versions(),
            "formula": (extra or {}).get("formula"),
            "vcov": (extra or {}).get("vcov"),
            "fe": (extra or {}).get("fe"),
            "weights": (extra or {}).get("weights"),
            "dropped_vars": (extra or {}).get("dropped_vars", []),
            "data_hash": (extra or {}).get("data_hash"),
            "sample_hash": (extra or {}).get("sample_hash"),
        },
        "extra": extra or {},
    }
    payload = _clean(payload)
    payload["content_sha256"] = content_hash(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path = result_dir() / f"{table_id}.json"
    _atomic_write(path, text)
    payload["_result_path"] = str(path)
    payload["_result_sha256"] = _sha(text)

    matched = sum(1 for r in rows.values() if r.get("status") in {"ok", "combined"})
    print(
        f"[econlab] emitted {table_id}: {matched}/{len(rows)} terms, N={payload['n']}, "
        f"estimator={extracted.kind} -> {path.name}"
    )
    return payload


def emit_table(
    table_id: str,
    rows: list[dict],
    columns: list[str],
    caption: str = "",
    extra: dict | None = None,
) -> dict:
    """For descriptive tables that are not regression output."""
    payload = {
        "schema_version": "1.0",
        "table_id": table_id,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "sdk",
        "kind": "table",
        "caption": caption,
        "columns": columns,
        "rows": rows,
        "extra": extra or {},
    }
    payload = _clean(payload)
    payload["content_sha256"] = content_hash(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path = result_dir() / f"{table_id}.json"
    _atomic_write(path, text)
    payload["_result_path"] = str(path)
    print(f"[econlab] emitted table {table_id}: {len(rows)} rows -> {path.name}")
    return payload


def emit_check(name: str, ok: bool, detail: str = "") -> None:
    """Record a sanity assertion made by the script itself."""
    path = result_dir() / "_checks.jsonl"
    line = json.dumps({"check": name, "ok": bool(ok), "detail": detail}, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(f"[econlab] check {name}: {'ok' if ok else 'FAIL'}{(' - ' + detail) if detail else ''}")


def emit_spec_request(table_id: str, reason: str, diff: dict | None = None) -> None:
    """Ask a human to change the frozen protocol. Halts the script."""
    path = result_dir() / f"{table_id}.spec_request.json"
    _atomic_write(
        path,
        json.dumps(
            {"table_id": table_id, "reason": reason, "diff": diff or {}, "requested_at": _dt.datetime.now().isoformat()},
            ensure_ascii=False,
            indent=2,
        ),
    )
    print(f"[econlab] SPEC_REQUEST {table_id}: {reason}")
    raise SpecRequested(table_id, reason)
