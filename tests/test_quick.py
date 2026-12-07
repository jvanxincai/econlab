"""快速任务：一句话需求 -> 表和图，不跑论文流水线。

两层回归点：
1. 中文需求能不能翻对任务（描述统计 / 分布 / 相关 / 趋势 / 分组 / 回归）；
2. 路由只做校验与转发，计算失败要变成 400 而不是 500。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from econlab import pipeline, quick
from econlab.api import app as api

COLS = ["家庭编号", "年份", "收入对数", "政策地区", "劳动供给", "城镇"]


@pytest.mark.parametrize(
    "prompt,task",
    [
        ("对这个数据做一个描述性统计", "summary"),
        ("看看收入对数的分布", "dist"),
        ("变量之间的相关性", "corr"),
        ("主要指标随年份的变化趋势", "trend"),
        ("按政策地区分组比较各变量均值", "group"),
        ("劳动供给对收入对数的影响", "reg"),
    ],
)
def test_parse_intent_tasks(prompt, task):
    assert quick.parse_intent(prompt, COLS)["task"] == task


def test_parse_intent_var_order():
    """中文「A 对 B 的影响」：A 是解释变量，B 是被解释变量，顺序不能颠倒。"""
    got = quick.parse_intent("劳动供给对收入对数的影响", COLS)["vars"]
    assert got == ["劳动供给", "收入对数"]


def test_parse_intent_empty():
    with pytest.raises(quick.QuickError):
        quick.parse_intent("   ", COLS)


def test_parse_intent_unknown_var_is_ignored():
    got = quick.parse_intent("对利润做一个描述性统计", COLS)
    assert got["task"] == "summary" and got["vars"] == []


def test_demo_source_resolves():
    path, label, cols = quick.resolve_source("demo")
    assert path.name.endswith(".csv") and path.exists()
    assert "内置示例" in label
    assert "收入对数" in cols


@pytest.mark.parametrize("source", ["run:20200101-000000", "dataset:deadbeef0000", "run:../etc", "whatever:x"])
def test_bad_sources_raise(source):
    with pytest.raises(quick.QuickError):
        quick.resolve_source(source)


def test_sources_endpoint_lists_demo():
    client = TestClient(api.app)
    r = client.get("/api/quick/sources")
    assert r.status_code == 200
    ids = [s["id"] for s in r.json()["sources"]]
    assert "demo" in ids


def test_quick_endpoint_ok(monkeypatch):
    def fake(path, intent):
        return {
            "ok": True, "task": intent["task"], "title": "描述性统计",
            "cards": [{"kind": "table", "id": "Q1", "title": "描述性统计",
                       "columns": [{"key": "var", "label": "变量"}],
                       "rows": [{"var": "收入对数"}], "note": ""}],
            "n_rows": 10, "n_cols": 2, "numeric_cols": ["收入对数"],
        }

    monkeypatch.setattr(quick, "_compute", fake)
    client = TestClient(api.app)
    r = client.post("/api/quick", json={"prompt": "对这个数据做一个描述性统计", "source": "demo"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "summary"
    assert body["cards"][0]["kind"] == "table"
    assert body["source_label"].startswith("内置示例")


def test_quick_endpoint_empty_prompt_is_400():
    client = TestClient(api.app)
    r = client.post("/api/quick", json={"prompt": "", "source": "demo"})
    assert r.status_code == 400


def test_quick_endpoint_bad_source_is_400():
    client = TestClient(api.app)
    r = client.post("/api/quick", json={"prompt": "描述性统计", "source": "run:bad"})
    assert r.status_code == 400


@pytest.mark.skipif(not pipeline.ANALYSIS_PY.exists(), reason="需要分析解释器（pandas）")
def test_quick_real_summary():
    """真跑一次示例数据：端到端应给出八列描述统计。"""
    body = quick.run("对这个数据做一个描述性统计", "demo")
    assert body["task"] == "summary"
    card = body["cards"][0]
    assert card["kind"] == "table"
    keys = [c["key"] for c in card["columns"]]
    assert keys == ["var", "n", "mean", "p25", "p75", "sd", "max", "min"]
    assert card["rows"] and card["rows"][0]["n"] > 0
    # 编号列不该被当成统计变量
    assert all(r["var"] != "家庭编号" for r in card["rows"])
