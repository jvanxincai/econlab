"""textvar_run 脚本级接线测试：临时 run → 合并 → 吸收检测 → T10 → manifest。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from econlab.pipeline import Runner

pytest.importorskip("pyfixest")


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    # 构造一个最小但可估的面板：10 家企业 × 4 年，含 0/1 暴露度 soe。
    rows = []
    rng = np.random.default_rng(0)
    for firm in range(10):
        for year in (2002, 2003, 2004, 2005):
            x = rng.normal()
            soe = firm % 2
            y = 0.5 * x + 0.2 * soe + rng.normal(scale=0.1)
            rows.append({"firm": firm, "year": year, "y": y, "x": x,
                         "ctrl": rng.normal(), "soe": soe})
    panel = pd.DataFrame(rows)
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "results").mkdir()
    panel.to_csv(run / "data" / "panel.csv", index=False)
    design = {
        "kind": "panel", "outcome": "y", "key": ["x"], "controls": ["ctrl"],
        "fe": ["firm", "year"], "cluster": "firm",
    }
    (run / "config.json").write_text(json.dumps({"design": design}), encoding="utf-8")

    analysis = {
        "year_counts": {"2002": 10, "2003": 12, "2004": 15, "2005": 20},
        "topic_year": {
            "贸易救济(反倾销/反补贴/保障措施)": {
                "2002": 3, "2003": 4, "2004": 6, "2005": 9,
            },
            "关税/税率调整": {"2002": 1, "2003": 1, "2004": 2, "2005": 2},
        },
        "fulltext": {"countries": [["美国", 60], ["欧盟", 40]]},
    }
    ja = tmp_path / "analysis.json"
    ja.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")
    return run, ja


def test_textvar_run_end_to_end(run_dir, monkeypatch):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import textvar_run

    run, ja = run_dir
    rc = textvar_run.main(["--run", str(run), "--analysis", str(ja), "--exposure", "soe"])
    assert rc == 0

    # T10 结果落盘且含 key + textvar 两个系数
    t10 = json.loads((run / "results" / "T10.json").read_text(encoding="utf-8"))
    assert set(t10["terms"]) == {"key", "textvar"}
    assert t10["terms"]["textvar"]["coef"] is not None

    # meta 记录吸收检测与交互项
    meta = json.loads((run / "results" / "textvar_meta.json").read_text(encoding="utf-8"))
    assert meta["absorbed_by_year_fe"] is True
    assert meta["regressor"] == "tvf_epu_x_soe"

    # 增强面板含年度变量与交互项
    enriched = pd.read_csv(run / "data" / "panel_textvar.csv")
    assert "tvf_epu" in enriched.columns and "tvf_epu_x_soe" in enriched.columns

    # manifest 自动收录 T10（无需改前端）：用真实 Runner 指向临时 run 目录。
    import econlab.pipeline as pipeline
    monkeypatch.setattr(pipeline, "RUNS", run.parent)
    m = pipeline.Runner(run.name).manifest()
    assert "T10" in m["results"]
