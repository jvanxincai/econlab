"""本轮三处改动的回归测试。

1. 描述性统计只保留 变量/观测数/均值/P25/P75/标准差/最大值/最小值 八列；
2. 中介机制检验报告 Sobel、Goodman、Aroian 与 Bootstrap 四项结果，
   且三个解析近似的方差关系必须成立（|z_Aroian| ≤ |z_Sobel| ≤ |z_Goodman|）；
3. 聚类层级不再是必填项：Design.validate 不再报"需要指定聚类层级"；
4. T9 推断口径比较表的第 (1) 列"裸混合 OLS"不含控制变量。

涉及 pandas 的部分按仓库既有做法放到分析环境（.venv-analysis）的子进程里跑，
而不是在 app venv 里假装能 import。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"

needs_analysis = pytest.mark.skipif(not ANALYSIS_PY.exists(), reason="需要分析环境（.venv-analysis）")


def _run(code: str) -> dict:
    proc = subprocess.run(
        [str(ANALYSIS_PY), "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------- 1. 描述统计列


def test_summary_table_keeps_eight_columns_only():
    """列头顺序：变量、观测数、均值、P25、P75、标准差、最大值、最小值。

    早先表里还有中位数列，用户明确要求去掉；行数据里 p50 键即使还在，
    也不该再渲染成表头。
    """
    from econlab.report.tables import render_summary_table

    rows = [{"var": "y", "code": "y", "n": 100, "mean": 1.5, "sd": 0.2,
             "min": 1.0, "p25": 1.4, "p75": 1.6, "max": 2.0, "p50": 1.5}]
    r = render_summary_table("T1", "描述性统计", rows, note="注")
    head = r.tex.split("\\midrule")[0]
    for want in ("变量", "观测数", "均值", "P25", "P75", "标准差", "最大值", "最小值"):
        assert want in head, f"表头缺 {want}"
    assert "中位数" not in r.tex
    assert head.count("&") == 7  # 八列


# --------------------------------------------------------------------- 2. 聚类非必填


def test_cluster_is_no_longer_required():
    """聚类层级不是必填项：留空时设计校验必须放行。

    标准误的口径是模型设定的一部分而非表单必填——混合 OLS 没有可聚的层面，
    硬要求选一个只会逼用户随便点一个。
    """
    from econlab.design import Design

    d = Design(kind="panel", outcome="y", key=["x"], controls=["c1"], fe=["firm"])
    problems = d.validate()
    assert not any("聚类" in p for p in problems), problems


# ------------------------------------------------------- 3+4. 中介四检验 / T9 阶梯

_MAKE_CTX = """
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(%r)
spec = importlib.util.spec_from_file_location("estgen", ROOT / "scripts" / "estimate_generic.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

from econlab.design import Design

def make_ctx(tmp, cluster):
    # x、m 必须在 firm 内有变异，否则会被个体固定效应整个吸收，
    # 中介三步法一步都估不出来（回归测试第一次就栽在这里）。
    rng = np.random.default_rng(7)
    n = 240
    firm = np.arange(n) %% 40
    yr = 2000 + np.arange(n) %% 6
    x = rng.normal(size=n)
    m = 0.6 * x + rng.normal(scale=0.5, size=n)
    y = -0.4 * x + 0.3 * m + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({
        "y": y, "x": x, "m": m,
        "c1": rng.normal(size=n),
        "firm": firm, "yr": yr,
    })
    panel = tmp / "panel.csv"
    df.to_csv(panel, index=False)
    info = {
        "labels": {c: c for c in df.columns},
        "binary": {}, "ranges": {}, "roles": {},
        "resolved": {
            "outcome": "y", "key": ["x"], "controls": ["c1"], "fe": ["firm"],
            "cluster": cluster, "cluster_default": False, "mediators": ["m"],
            "unit": "firm", "time": "yr",
        },
    }
    design = Design(outcome="y", key=["x"], controls=["c1"], fe=["firm"],
                    cluster=cluster, kind="panel")
    return mod.Ctx(panel, info, design)
""" % str(ROOT)


@needs_analysis
def test_mechanism_reports_four_tests_with_consistent_variance(tmp_path):
    """四项检验都要报，且 |z_Aroian| <= |z_Sobel| <= |z_Goodman|。

    三者点估计相同，方差只差 s_a^2 s_b^2 一项：Aroian 加、Goodman 减，
    所以 z 的绝对值必然 Aroian 最小、Goodman 最大。Bootstrap 也必须给出
    区间两端——只报点估计等于没报。
    """
    out = _run(_MAKE_CTX + """
import tempfile, json
from pathlib import Path
with tempfile.TemporaryDirectory() as td:
    ctx = make_ctx(Path(td), "firm")
    mod.emit_table = lambda *a, **k: None
    made = mod.mechanism(ctx, boot_reps=60)
    m = made[0]
    print(json.dumps({
        "n_made": len(made),
        "sobel_z": m["sobel_z"], "goodman_z": m["goodman_z"], "aroian_z": m["aroian_z"],
        "sobel_p": m["sobel_p"], "goodman_p": m["goodman_p"], "aroian_p": m["aroian_p"],
        "boot_se": m["boot_se"], "boot_ci_lo": m["boot_ci_lo"],
        "boot_ci_hi": m["boot_ci_hi"], "boot_p": m["boot_p"], "boot_reps": m["boot_reps"],
    }))
""")
    assert out["n_made"] == 1
    for f in ("sobel_z", "sobel_p", "goodman_z", "goodman_p",
              "aroian_z", "aroian_p", "boot_se", "boot_ci_lo", "boot_ci_hi", "boot_p"):
        assert out[f] is not None, f"缺 {f}"
    assert abs(out["aroian_z"]) <= abs(out["sobel_z"]) + 1e-9
    assert abs(out["sobel_z"]) <= abs(out["goodman_z"]) + 1e-9
    assert out["boot_ci_lo"] <= out["boot_ci_hi"]
    assert out["boot_reps"] == 60


@needs_analysis
def test_t9_first_column_is_bare_ols(tmp_path):
    """T9 的阶梯：第 (1) 列不含控制变量，第 (2) 列起才加。

    早先两列设定完全相同，系数一模一样，"加控制变量"这列等于白放。
    """
    out = _run(_MAKE_CTX + """
import tempfile, json
from pathlib import Path
captured = []
def fake_fit(ctx, table_id, col, **kw):
    captured.append((col, kw.get("controls"), list(kw.get("fe") or []), kw.get("cluster")))
    return {"terms": {"key": {"coef": -0.1, "se": 0.01, "p": 0.01}}, "n": 10}
mod.fit = fake_fit
with tempfile.TemporaryDirectory() as td:
    ctx = make_ctx(Path(td), "firm")
    made = mod.vcov_compare(ctx)
print(json.dumps({
    "cols": [c["col"] for c in made],
    "controls": {c: ctl for c, ctl, _, _ in captured},
    "fe": {c: fe for c, _, fe, _ in captured},
    "cluster": {c: cl for c, _, _, cl in captured},
}))
""")
    assert out["cols"] == ["v1", "v2", "v3", "v4", "v5", "v6", "v7"]
    assert out["controls"]["v1"] is False, "第 (1) 列必须不含控制变量"
    assert out["controls"]["v2"] is True
    assert out["fe"]["v1"] == [] and out["fe"]["v2"] == []
    assert out["fe"]["v3"] == ["firm"]
    assert set(out["fe"]["v7"]) == {"firm", "yr"}
    assert out["cluster"]["v1"] is None and out["cluster"]["v4"] == "firm"
    assert "firm" in out["cluster"]["v7"] and "yr" in out["cluster"]["v7"]


@needs_analysis
def test_bootstrap_time_budget_stops_early_without_crash():
    """大数据下 500 次重抽会拖垮子进程；时间预算必须能提前收尾且结果自洽。

    给一个较长样本 + 极短预算，验证：① 函数快速返回不崩；② 结果若非空，
    带的 boot_reps 小于请求值、boot_budget_hit=True，且置信区间两端有序。
    """
    out = _run("""
import importlib.util, tempfile, json, time
import numpy as np, pandas as pd
from pathlib import Path
spec = importlib.util.spec_from_file_location("estgen", Path("scripts/estimate_generic.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

rng = np.random.default_rng(7)
n = 3000
x = rng.normal(size=n)
m = 0.6 * x + rng.normal(scale=0.5, size=n)
y = 0.3 * m + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x": x, "m": m, "c1": rng.normal(size=n),
                   "firm": rng.integers(0, 400, n)})
# 用已知的点估计附近值做 a、b（与组内估计一致即可通过对照）
a = 0.6; b = 0.3
t0 = time.monotonic()
res = mod._cluster_bootstrap(df, y="y", key="x", med="m", controls=["c1"],
                             fe=[], cluster="firm", a=a, b=b, reps=5000,
                             time_budget_s=0.05)
elapsed = time.monotonic() - t0
print(json.dumps({"elapsed": round(elapsed, 2), "res": res}))
""")
    res = out["res"]
    assert out["elapsed"] < 20, f"预算没起作用，耗时 {out['elapsed']}s"
    if res:
        assert res.get("boot_budget_hit") is True
        assert res["boot_reps"] < 5000
        assert res["boot_ci_lo"] <= res["boot_ci_hi"]
