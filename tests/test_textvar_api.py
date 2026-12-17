"""/api/textvar 端点测试：上传分析 JSON → 子进程回归 → 结构化结果。

用真实的最小面板与分析环境子进程跑通，不 mock 回归本身，确保端到端接线有效。
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from econlab import pipeline
from econlab.api import app as api

pytest.importorskip("pyfixest")


@pytest.fixture
def client(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    run = runs / "20260101-000000"
    (run / "data").mkdir(parents=True)
    rows = []
    for firm in range(1, 11):
        for year in (2002, 2003, 2004):
            rows.append({
                "firm": firm, "year": year,
                "y": 0.5 * firm + 0.01 * year + np.random.default_rng(firm).normal(0, 0.1),
                "x": np.random.default_rng(firm + year).normal(),
                "soe": firm % 2,
            })
    pd.DataFrame(rows).to_csv(run / "data" / "panel.csv", index=False)
    (run / "config.json").write_text(json.dumps({
        "design": {"outcome": "y", "key": ["x"], "controls": [], "fe": ["firm", "year"],
                   "cluster": "firm", "time": "year"}
    }), encoding="utf-8")
    monkeypatch.setattr(pipeline, "RUNS", runs)
    monkeypatch.setattr(api, "_analysis_py", lambda: sys.executable)
    return TestClient(api.app), run


def _analysis_bytes():
    return json.dumps({
        "year_counts": {"2002": 10, "2003": 20, "2004": 30},
        "topic_year": {
            "贸易救济(反倾销)": {"2002": 3, "2003": 9, "2004": 12},
            "关税调整": {"2002": 2, "2003": 4, "2004": 9},
            "卫生检疫": {"2002": 5, "2003": 7, "2004": 9},
        },
    }, ensure_ascii=False).encode("utf-8")


def test_textvar_endpoint_end_to_end(client):
    c, run = client
    r = c.post("/api/textvar", data={"run_id": run.name, "var": "tvf_epu", "exposure": "soe"},
               files={"analysis": ("analysis_results.json", _analysis_bytes(), "application/json")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["table"] == "T10"
    assert d["absorbed_by_year_fe"] is True
    assert d["regressor"] == "tvf_epu_x_soe"
    assert set(d["terms"]) >= {"key", "textvar"}
    assert d["terms"]["textvar"]["coef"] is not None
    assert any(x["Variable"] == "tvf_epu" for x in d["definitions"])
    # 产物落盘
    assert (run / "results" / "T10.json").exists()
    assert (run / "data" / "panel_textvar.csv").exists()


def test_textvar_rejects_bad_json(client):
    c, run = client
    r = c.post("/api/textvar", data={"run_id": run.name},
               files={"analysis": ("bad.json", b"not json", "application/json")})
    assert r.status_code == 400


def test_textvar_rejects_missing_year_counts(client):
    c, run = client
    r = c.post("/api/textvar", data={"run_id": run.name},
               files={"analysis": ("bad.json", b'{"foo": 1}', "application/json")})
    assert r.status_code == 400


def test_textvar_404_for_unknown_run(client):
    c, _ = client
    r = c.post("/api/textvar", data={"run_id": "nope"},
               files={"analysis": ("a.json", _analysis_bytes(), "application/json")})
    assert r.status_code == 404
