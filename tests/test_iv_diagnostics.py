"""2SLS 的识别与弱工具检验：Anderson 规范相关性 LM 与 Cragg–Donald Wald F。

两层回归点：
1. 表格渲染是纯字符串工作，不需要 numpy，在 Web 解释器里就能测；
2. 统计量本身要跟数据对得上——强工具下 CD 应该远超 16.38，无关工具下应该低于 10。
   这一层必须用分析解释器跑（那里才有 pyfixest），所以走子进程。
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from econlab import pipeline
from econlab.report.tables import render_iv_tests_table

DIAG = {
    "n": 25000,
    "n_instr": 1,
    "partial_r2": 0.0531,
    "anderson_lm": 1328.2,
    "anderson_df": 1,
    "anderson_p": 1e-290,
    "cd_f": 1402.6,
    "cd_df1": 1,
    "cd_df2": 24998,
    "cd_p": 1e-298,
}


def test_iv_table_reports_both_statistics():
    render = render_iv_tests_table(
        "T4s",
        "2SLS 的识别与弱工具检验",
        DIAG,
        instrument="同行合作均值",
        endogenous="合作研发",
        first_stage_f=1220.3,
        note="测试",
    )
    tex = render.tex
    assert "Anderson" in tex and "Cragg--Donald" in tex
    assert "1328.2" in tex and "1402.6" in tex
    # 恰好识别时不能报过度识别检验：那会凭空造出一个 J 值
    assert "Sargan" not in tex
    # 网页端靠 layout 直接排这张表，缺了 head/rows 会渲染成空表
    assert render.layout["kind"] == "rows"
    assert render.layout["head"][0] == "统计量"
    assert any("Anderson" in row[0] for row in render.layout["rows"])
    # 数值要进 values.json，否则门禁无法追溯
    assert render.values["T4s"]["anderson_lm"] == pytest.approx(1328.2)


def test_iv_table_flags_weak_instrument():
    weak = dict(DIAG, cd_f=6.2, anderson_lm=120.0, anderson_p=1e-27, cd_p=0.013)
    tex = render_iv_tests_table("T4s", "弱工具", weak).tex
    assert "弱工具：系数偏差可能很大" in tex


def test_iv_table_flags_unidentified():
    bad = dict(DIAG, anderson_lm=0.4, anderson_p=0.53)
    tex = render_iv_tests_table("T4s", "不可识别", bad).tex
    assert "不可识别" in tex


def test_iv_table_reports_sargan_when_overidentified():
    over = dict(DIAG, n_instr=2, cd_f=None, sargan=1.7, sargan_df=1, sargan_p=0.19)
    tex = render_iv_tests_table("T4s", "过度识别", over).tex
    assert "Sargan" in tex and "不拒绝工具外生" in tex


@pytest.mark.skipif(not pipeline.ANALYSIS_PY.exists(), reason="需要分析解释器（pyfixest）")
def test_iv_diagnostics_match_instrument_strength():
    """强工具 CD 要大、无关工具 CD 要小，且 LM 与 CD 同向。"""
    code = r"""
import json, sys
sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
import estimate_generic as eg

rng = np.random.default_rng(7)
n = 4000
z = rng.normal(size=n)
u = rng.normal(size=n)
# 强工具：内生变量里有一半来自 z
x = 1.5 * z + 0.8 * rng.normal(size=n)
y = 0.7 * x + u
df = pd.DataFrame({"y": y, "x": x, "z": z, "w": rng.normal(size=n)})
strong = eg._iv_diagnostics(df, "y", "x", ["w"], [], ["z"])

# 无关工具：z2 与 x 独立
z2 = rng.normal(size=n)
df2 = df.assign(z=z2)
weak = eg._iv_diagnostics(df2, "y", "x", ["w"], [], ["z"])
print(json.dumps({"strong": strong, "weak": weak}))
"""
    out = subprocess.run(
        [str(pipeline.ANALYSIS_PY), "-c", code],
        cwd=str(pipeline.ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert out.returncode == 0, out.stderr[-800:]
    data = json.loads(out.stdout.strip().splitlines()[-1])
    strong, weak = data["strong"], data["weak"]

    assert strong["n"] == 4000 and strong["n_instr"] == 1
    # Anderson LM 就是 n * 偏 R²，两者必须自洽
    assert strong["anderson_lm"] == pytest.approx(strong["n"] * strong["partial_r2"], rel=1e-9)
    assert strong["cd_f"] > 16.38
    assert strong["anderson_p"] < 0.001
    assert weak["cd_f"] < 10
    assert weak["anderson_lm"] < strong["anderson_lm"] / 10
    # 恰好识别：没有过度识别检验
    assert "sargan" not in strong


def test_iv_diagnostics_overidentified_keeps_cd_empty():
    """两个工具、一个内生变量：CD 的真值是最小特征值，解析式不适用，必须留空并报 Sargan。"""
    code = r"""
import json, sys
sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
import pyfixest as pf
import estimate_generic as eg

rng = np.random.default_rng(11)
n = 3000
z1 = rng.normal(size=n)
z2 = rng.normal(size=n)
u = rng.normal(size=n)
x = 0.9 * z1 + 0.6 * z2 + rng.normal(size=n)
y = 0.5 * x + u
df = pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2, "w": rng.normal(size=n)})
m = pf.feols("y ~ w | x ~ z1 + z2", data=df)
d = eg._iv_diagnostics(df, "y", "x", ["w"], [], ["z1", "z2"], resid=np.asarray(m.resid(), dtype=float))
print(json.dumps(d))
"""
    out = subprocess.run(
        [str(pipeline.ANALYSIS_PY), "-c", code],
        cwd=str(pipeline.ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert out.returncode == 0, out.stderr[-800:]
    diag = json.loads(out.stdout.strip().splitlines()[-1])

    assert diag["n_instr"] == 2
    assert diag["anderson_df"] == 2
    # 单工具才有解析 CD；多工具留空，由表注写明需 ivreg2 复核
    assert diag.get("cd_f") is None
    # 两个工具一个内生变量 → 过度识别约束 1 个
    assert diag["sargan"] is not None and diag["sargan_df"] == 1
