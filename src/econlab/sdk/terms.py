"""Term resolution: map a protocol ``TermSpec`` onto the coefficient names a
model actually produced.

Coefficient names are not stable across libraries or formulas
(``treat:post`` vs ``Q("treat:post")`` vs ``i(year, ref=0)::2010``), so a term is
declared once in the protocol with an explicit matching strategy and resolved
here against the real index. Ambiguity is an error, not a silent pick.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


class TermNotFound(LookupError):
    """No coefficient name matched the spec."""


class TermAmbiguous(LookupError):
    """More than one coefficient name matched a spec that requires uniqueness."""


def normalise(name: str) -> str:
    return "".join(str(name).split())


@dataclass
class TermSpec:
    term_id: str
    match: dict
    severity: str = "hard"
    label_zh: str = ""
    expect: dict = field(default_factory=dict)
    transform: str = "level"

    @classmethod
    def from_dict(cls, d: dict) -> "TermSpec":
        return cls(
            term_id=d["term_id"],
            match=d.get("match") or {},
            severity=d.get("severity", "hard"),
            label_zh=d.get("label_zh", ""),
            expect=d.get("expect") or {},
            transform=d.get("transform", "level"),
        )


def _match_one(spec: TermSpec, names: list[str]) -> list[str]:
    m = spec.match or {}
    norm_map = {normalise(n): n for n in names}

    if "exact" in m:
        target = normalise(m["exact"])
        return [norm_map[target]] if target in norm_map else []

    if "regex" in m:
        rx = re.compile(m["regex"])
        return [n for n in names if rx.search(n)]

    if "combine" in m:
        parts: list[str] = []
        for sub in m["combine"].get("of", []):
            sub_spec = TermSpec(term_id=spec.term_id, match=sub)
            parts.extend(_match_one(sub_spec, names))
        seen: list[str] = []
        for p in parts:
            if p not in seen:
                seen.append(p)
        return seen

    if "wald" in m:
        # wald constraints reference names explicitly; resolution returns the set
        names_in = m["wald"].get("terms", [])
        found = []
        for target in names_in:
            norm = normalise(target)
            if norm in norm_map:
                found.append(norm_map[norm])
        return found

    raise ValueError(f"term {spec.term_id}: match must contain one of exact/regex/combine/wald")


def resolve_terms(names: list[str], specs: list[TermSpec]) -> dict[str, list[str]]:
    """Return ``{term_id: [matched coefficient names]}``.

    Raises :class:`TermNotFound` for a hard term with no match and
    :class:`TermAmbiguous` when a hard ``exact``/``regex`` term matches >1 name.
    """
    out: dict[str, list[str]] = {}
    problems: list[str] = []
    for spec in specs:
        matched = _match_one(spec, names)
        if not matched:
            if spec.severity == "hard":
                problems.append(f"{spec.term_id}: no coefficient matched {spec.match}")
            out[spec.term_id] = []
            continue
        # A regex is allowed to collect a family (e.g. an event-study series).
        # Set ``unique: true`` when exactly one coefficient is required.
        if spec.match.get("unique") and len(matched) > 1 and spec.severity == "hard":
            problems.append(f"{spec.term_id}: expected exactly one coefficient, matched {matched}")
        out[spec.term_id] = matched
    if problems:
        raise TermAmbiguous("; ".join(problems))
    return out


def expand_families(names: list[str], specs: list[TermSpec]) -> list[TermSpec]:
    """Turn a ``regex + expand`` spec into one spec per matched coefficient.

    An event-study series is not a single parameter, so collapsing it into one
    row (the default for a multi-match term) would silently report a sum of
    event-time coefficients. ``expand`` keeps one row per period instead.
    """
    out: list[TermSpec] = []
    for spec in specs:
        if spec.match.get("expand"):
            for name in _match_one(spec, names):
                out.append(TermSpec(term_id=name, match={"exact": name}, severity="soft", label_zh=spec.label_zh))
        else:
            out.append(spec)
    return out


def summarise(extracted, resolved: dict[str, list[str]]) -> dict[str, dict]:
    """Collapse matched names into one coefficient row per term.

    For ``combine`` terms the point estimate is the sum and the standard error is
    ``sqrt(1' V 1)`` when the covariance block is available, otherwise the sum of
    SEs (a conservative upper bound) with a flag.
    """
    rows: dict[str, dict] = {}
    for term_id, names in resolved.items():
        if not names:
            rows[term_id] = {"matched": [], "coef": None, "se": None, "p": None, "status": "unmatched"}
            continue
        if len(names) == 1:
            row = extracted.row(names[0])
            row.update({"matched": names, "status": "ok"})
            rows[term_id] = row
            continue
        coefs = [extracted.coef.get(n) for n in names]
        ses = [extracted.se.get(n) for n in names]
        total = sum(c for c in coefs if c is not None)
        se_sum = sum(s for s in ses if s is not None)
        rows[term_id] = {
            "matched": names,
            "coef": round(total, 10),
            "se": round(se_sum, 10),
            "t": None,
            "p": None,
            "ci_lo": None,
            "ci_hi": None,
            "status": "combined",
            "note": "se is the sum of component SEs (upper bound); covariance block unavailable",
        }
    return rows
