"""网页交互图的数据通道：manifest 新增 figures / chart_data。

关键回归点：新增字段不能动原有 tables / results / downloads 的结构，否则
「表格」「结果 JSON」「复现文件」三处前端渲染会一起坏掉。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from econlab import pipeline
from econlab.api import app as api

RUN_ID = "20260101-000000"


def _write(p: Path, obj: dict) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _term(coef=0.15, se=0.01, with_ci=True):
    row = {"coef": coef, "se": se, "t": 15.0, "p": 0.0}
    if with_ci:
        row.update({"ci_lo": coef - 0.02, "ci_hi": coef + 0.02})
    return row


@pytest.fixture()
def run_dir(tmp_path):
    d = tmp_path / "runs" / RUN_ID
    (d / "results").mkdir(parents=True)
    (d / "paper" / "figures").mkdir(parents=True)
    (d / "paper" / "tables").mkdir(parents=True)
    _write(d / "config.json", {"mode": "synthetic", "design": {"kind": "panel"}})
    _write(d / "paper" / "build_report.json", {"ok": True, "pages": 9})
    (d / "log.jsonl").write_text("", encoding="utf-8")

    plan = {
        "main_col": "c4",
        "t2": [
            {"col": "c1", "label": "(1) 混合 OLS"},
            {"col": "c2", "label": "(2) 加控制变量"},
        ],
        "t4": [
            {"col": "c1", "label": "基准设定", "kind": "base"},
            {"col": "c2", "label": "替换因变量", "kind": "alt"},
            {"col": "c3", "label": "1%/99% 缩尾", "kind": "winsor"},
        ],
        "t8": {"policy_year": 2013, "terms": ["ES_m2", "ES_p0"]},
        "f2": {"reps": 40},
        "has_did": True,
        "term_order": ["key"],
        "term_labels": {"key": "合作研发"},
    }
    _write(d / "results" / "_plan.json", plan)

    _write(d / "results" / "T2_c1.json", {"terms": {"key": _term(0.15)}})
    _write(d / "results" / "T2_c2.json", {"terms": {"key": _term(0.20)}})
    _write(d / "results" / "T4_c1.json", {"terms": {"key": _term(0.18)}})
    _write(d / "results" / "T4_c2.json", {"terms": {"key": _term(0.99)}})  # alt：必须被跳过
    _write(d / "results" / "T4_c3.json", {"terms": {"key": _term(0.16, with_ci=False)}})
    _write(d / "results" / "T8.json", {
        "terms": {"ES_m2": _term(0.01, 0.02), "ES_p0": _term(0.17, 0.02)},
    })
    _write(d / "results" / "F2.json", {
        "rows": [{"beta": 0.002}, {"beta": -0.017}, {"beta": 0.004}],
        "extra": {
            "real_beta": 0.15098, "p_value": 0.0, "reps": 40,
            "sd_placebo": 0.0119, "mean_placebo": 0.0004,
        },
    })
    for fid in ("F1", "F2", "F3"):
        (d / "paper" / "figures" / f"{fid}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    return tmp_path / "runs", d


def _runner(d: Path) -> pipeline.Runner:
    r = pipeline.Runner.__new__(pipeline.Runner)
    r.run_id = d.name
    r.dir = d
    r.log_path = d / "log.jsonl"
    r._seq = 0
    r._lock = threading.Lock()
    r.status = "done"
    r.steps = []
    r.config = pipeline.load_config(d)
    return r


def test_manifest_new_keys_and_old_consumers_untouched(run_dir):
    _, d = run_dir
    m = _runner(d).manifest()
    assert "figures" in m and "chart_data" in m
    assert isinstance(m["tables"], list)
    # 原有 results 仍是裁剪后的 {coef,se,p}，F2（rows 结构）仍被跳过
    assert set(m["results"]["T2_c1"]["terms"]["key"]) == {"coef", "se", "p"}
    assert "F2" not in m["results"]
    assert m["downloads"] == []


def test_chart_data_preserves_ci_and_falls_back(run_dir):
    _, d = run_dir
    cd = _runner(d).manifest()["chart_data"]
    specs = cd["coefplot"]["specs"]
    assert len(specs) == 4                      # 2 个 t2 + t4 的 base/winsor（alt 跳过）
    first = specs[0]
    assert first["spec"] == "T2_c1"
    assert first["ci_lo"] == pytest.approx(0.13)
    assert first["ci_hi"] == pytest.approx(0.17)
    # 缺 CI 的列按 coef ± 1.96 se 兜底
    last = specs[-1]
    assert last["spec"] == "T4_c3"
    assert last["ci_lo"] == pytest.approx(0.16 - 1.96 * 0.01)
    assert last["ci_hi"] == pytest.approx(0.16 + 1.96 * 0.01)


def test_event_study_adds_omitted_base_period(run_dir):
    _, d = run_dir
    cd = _runner(d).manifest()["chart_data"]
    pts = cd["event_study"]["sources"][0]["points"]
    assert [p["k"] for p in pts] == [-2, -1, 0]
    base = next(p for p in pts if p["is_base"])
    assert base["k"] == -1 and base["coef"] == 0


def test_manifest_includes_f2_rows_and_extra(run_dir):
    _, d = run_dir
    cd = _runner(d).manifest()["chart_data"]
    p = cd["placebo"]
    assert p["betas"] == [0.002, -0.017, 0.004]
    assert p["real_beta"] == 0.15098
    assert p["p_value"] == 0.0
    assert p["reps"] == 40
    assert p["sd_placebo"] == 0.0119
    assert p["mean_placebo"] == 0.0004


def test_labels_from_plan_and_alt_columns_skipped(run_dir):
    _, d = run_dir
    cd = _runner(d).manifest()["chart_data"]
    assert cd["labels"]["t2"][0]["label"] == "(1) 混合 OLS"
    assert cd["labels"]["t8_terms"] == ["ES_m2", "ES_p0"]
    assert cd["labels"]["term_labels"]["key"] == "合作研发"
    assert all(s["spec"] != "T4_c2" for s in cd["coefplot"]["specs"])
    assert cd["coefplot"]["term_label"] == "合作研发"


def test_figures_list_depends_on_design_kind(run_dir):
    runs, d = run_dir
    m = _runner(d).manifest()
    assert [f["id"] for f in m["figures"]] == ["F1", "F2", "F3"]
    assert m["figures"][0]["type"] == "coefplot"
    assert m["figures"][0]["png"] == "paper/figures/F1.png"

    # F1 在 did 路径是事件研究图，且 did 没有 F3
    _write(d / "config.json", {"mode": "synthetic", "design": {"kind": "did"}})
    m2 = _runner(d).manifest()
    assert m2["figures"][0]["type"] == "event_study"
    assert all(f["id"] != "F3" for f in m2["figures"])

    # 最小运行只落一张图；删光图目录也不能让 manifest 崩
    for f in (d / "paper" / "figures").glob("*.png"):
        f.unlink()
    (d / "paper" / "figures" / "F1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert len(_runner(d).manifest()["figures"]) == 1
    (d / "paper" / "figures" / "F1.png").unlink()
    assert _runner(d).manifest()["figures"] == []


def test_optional_figures_only_when_present(run_dir):
    """F4/F5 是按需生成的选图：落盘才进 manifest，不存在的旧运行不受影响。"""
    runs, d = run_dir
    m = _runner(d).manifest()
    assert all(f["id"] not in ("F4", "F5") for f in m["figures"])

    figs = d / "paper" / "figures"
    (figs / "F4.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (figs / "F5.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (figs / "F5.analysis.txt").write_text("规格曲线说明", encoding="utf-8")
    m2 = _runner(d).manifest()
    by_id = {f["id"]: f for f in m2["figures"]}
    assert by_id["F4"]["type"] == "binscatter"
    assert by_id["F5"]["type"] == "spec_curve"
    assert by_id["F5"]["analysis"] == "规格曲线说明"
    assert by_id["F1"]["type"] == "coefplot"  # 既有语义不变


def test_manifest_does_not_draw_new_images(run_dir):
    _, d = run_dir
    figs = d / "paper" / "figures"
    before = sorted(p.name for p in figs.iterdir())
    _runner(d).manifest()
    assert sorted(p.name for p in figs.iterdir()) == before


def test_api_manifest_exposes_new_fields(run_dir, monkeypatch):
    runs, _ = run_dir
    monkeypatch.setattr(pipeline, "RUNS", runs)
    api._RUNNERS.clear()
    r = TestClient(api.app).get(f"/api/runs/{RUN_ID}/manifest")
    assert r.status_code == 200
    body = r.json()
    assert len(body["figures"]) == 3
    assert body["chart_data"]["coefplot"]["specs"]
