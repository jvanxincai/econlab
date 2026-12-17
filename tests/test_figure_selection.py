"""按论证任务选图：分箱散点（关系形态）与规格曲线（设定敏感度）。

两个函数都只读现成数据（panel.csv / results JSON），返回可核对的元数据字典，
并且缺数据要抛清楚的 ValueError 让调用方降级，而不是静默画一张空图。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.report.figures import binscatter, spec_curve  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


@pytest.fixture()
def panel(tmp_path):
    """非线性关系：y = x^2，用来验证分箱后箱均值形状与斜率方向。"""
    import pandas as pd

    p = tmp_path / "panel.csv"
    df = pd.DataFrame({
        "y": [v * v for v in range(1, 101)],
        "x": list(range(1, 101)),
        "ctrl": [v % 7 for v in range(1, 101)],
    })
    df.to_csv(p, index=False)
    return p


def test_binscatter_writes_png_and_metadata(tmp_path, panel):
    out = tmp_path / "F4.png"
    meta = binscatter(panel, out, x="x", y="y", n_bins=10)
    assert out.exists() and out.stat().st_size > 1000
    assert meta["n"] == 100 and meta["n_bins"] == 10
    assert len(meta["bin_x"]) == 10 and len(meta["bin_y"]) == 10
    assert meta["slope"] > 0  # x^2 单调上升


def test_binscatter_residualizes_controls(tmp_path, panel):
    base = binscatter(panel, tmp_path / "a.png", x="x", y="y", n_bins=10)
    ctrl = binscatter(panel, tmp_path / "b.png", x="x", y="y", n_bins=10, controls=["ctrl"])
    assert ctrl["controls"] == ["ctrl"]
    assert ctrl["n"] == base["n"]
    assert abs(ctrl["slope"] - base["slope"]) > 1e-6  # 控制后斜率确实变了


def test_binscatter_missing_column_raises(tmp_path, panel):
    with pytest.raises(ValueError, match="缺少列"):
        binscatter(panel, tmp_path / "x.png", x="nope", y="y")


def test_binscatter_too_few_rows_raises(tmp_path):
    import pandas as pd

    p = tmp_path / "small.csv"
    pd.DataFrame({"x": [1, 2], "y": [3, 4]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="不足以分"):
        binscatter(p, tmp_path / "x.png", x="x", y="y", n_bins=20)


@pytest.fixture()
def results(tmp_path):
    specs = {
        "T2_c1": 0.142, "T2_c2": 0.090, "T2_c3": 0.048, "T2_c4": 0.048,
        "T4_c2": 0.047, "T4_c4": 0.019, "T9_v5": 0.005,
    }
    for spec, coef in specs.items():
        (tmp_path / f"{spec}.json").write_text(json.dumps({
            "terms": {"key": {"coef": coef, "se": 0.01}},
        }), encoding="utf-8")
    return tmp_path


def _specs():
    return [(s, s) for s in ("T2_c1", "T2_c2", "T2_c3", "T2_c4", "T4_c2", "T4_c4", "T9_v5")]


def test_spec_curve_sorts_and_writes_png(tmp_path, results):
    out = tmp_path / "F5.png"
    meta = spec_curve(results, out, _specs())
    assert out.exists() and out.stat().st_size > 1000
    assert meta["n_specs"] == 7 and meta["sorted"] is True
    assert meta["coef"] == sorted(meta["coef"])  # 默认按系数排序
    assert all(lo <= c <= hi for c, lo, hi in zip(meta["coef"], meta["ci_lo"], meta["ci_hi"]))


def test_spec_curve_can_keep_spec_order(tmp_path, results):
    specs = _specs()[:3]
    meta = spec_curve(results, tmp_path / "F5.png", specs, sort_by_coef=False)
    assert meta["coef"] == [0.142, 0.090, 0.048]  # 原始由简到繁顺序


def test_spec_curve_skips_missing_specs(tmp_path, results):
    specs = [("T2_c1", "(1)"), ("NOPE", "(2)")]
    meta = spec_curve(results, tmp_path / "F5.png", specs)
    assert meta["n_specs"] == 1


def test_spec_curve_no_coefs_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="没有可用的系数"):
        spec_curve(empty, tmp_path / "x.png", _specs())
