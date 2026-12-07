"""The upload path: column mapping -> canonical panel.

Runs ``prepare_panel.py`` as a subprocess under the *analysis* interpreter, which
is how the pipeline invokes it. That keeps the test honest about the real
contract (a CSV in, a canonical CSV out) and lets it run without pandas in the
app venv.

What it pins: ``D = treat x post``; event dummies are treatment x relative-year
(a bare year dummy is collinear with the year fixed effects); optional columns
stay absent rather than being filled with zeros.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"
SCRIPT = ROOT / "scripts" / "prepare_panel.py"

pytestmark = pytest.mark.skipif(not ANALYSIS_PY.exists(), reason="需要分析环境（.venv-analysis）")

MAPPING = {
    "y": "收入",
    "treat": "政策地区",
    "id": "家庭编号",
    "time": "年份",       # alias for year
    "mediator": "工时",   # alias for m
    "controls": ["年龄"],
}


def _write_source(path: Path) -> None:
    rows = [["家庭编号", "年份", "收入", "政策地区", "工时", "年龄"]]
    for unit in range(1, 21):
        treat = 1 if unit <= 10 else 0
        for year in (2012, 2013, 2014, 2015):
            income = 10.0 + 0.2 * unit + 0.5 * treat * (year >= 2014)
            hours = 1.0 + 0.1 * treat * (year >= 2014)
            rows.append([unit, year, f"{income:.6f}", treat, f"{hours:.6f}", 30 + unit])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)


def _prepare(tmp_path: Path) -> tuple[list[dict], dict]:
    src = tmp_path / "user.csv"
    out = tmp_path / "panel.csv"
    info_path = tmp_path / "info.json"
    mapping_path = tmp_path / "mapping.json"
    _write_source(src)
    mapping_path.write_text(json.dumps(MAPPING, ensure_ascii=False), encoding="utf-8")

    proc = subprocess.run(
        [
            str(ANALYSIS_PY),
            str(SCRIPT),
            "--dataset", str(src),
            "--mapping", str(mapping_path),
            "--policy-year", "2014",
            "--out", str(out),
            "--info", str(info_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    with open(out, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows, json.loads(info_path.read_text(encoding="utf-8"))


def test_mapping_derives_treatment_and_panel_shape(tmp_path: Path) -> None:
    rows, info = _prepare(tmp_path)
    assert info["n_units"] == 20 and info["n_years"] == 4 and info["balanced"] is True
    for r in rows:
        expected = 1.0 if (float(r["treat"]) == 1 and int(r["year"]) >= 2014) else 0.0
        assert float(r["D"]) == expected


def test_alias_roles_land_in_canonical_columns(tmp_path: Path) -> None:
    rows, _ = _prepare(tmp_path)
    header = set(rows[0])
    assert {"y", "id", "year", "m", "w", "x_1"} <= header
    assert "工时" not in header and "收入" not in header


def test_event_dummies_are_interacted_with_treatment(tmp_path: Path) -> None:
    rows, _ = _prepare(tmp_path)
    header = set(rows[0])
    assert "ES_p0" in header and "ES_m2" in header
    control_2014 = [r for r in rows if float(r["treat"]) == 0 and int(r["year"]) == 2014]
    assert control_2014 and all(float(r["ES_p0"]) == 0 for r in control_2014)
    treated_2014 = [r for r in rows if float(r["treat"]) == 1 and int(r["year"]) == 2014]
    assert treated_2014 and all(float(r["ES_p0"]) == 1 for r in treated_2014)


def test_unmapped_optional_columns_stay_absent(tmp_path: Path) -> None:
    rows, info = _prepare(tmp_path)
    header = set(rows[0])
    for missing in ("region", "urban", "edu_high", "east"):
        assert missing not in header
    assert any("等权重" in n for n in info["notes"])
