"""回归锁：单位列与年份列撞车时不能崩，以及稳健性列的去重。

用户报过一次 ``ValueError: The column label 'year' is not unique``：他把"聚类到年份"
当成标准误层级，于是 ``prepare_generic`` 找到的年份列就是聚类列本身，
``_lag_by_unit_year`` 里 ``order_cols = [unit, time]`` 变成同一列出现两次。

这两件事都发生在分析环境（需要 pandas），所以按仓库既有做法用子进程跑，
而不是在 app venv 里假装能 import。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"

pytestmark = pytest.mark.skipif(not ANALYSIS_PY.exists(), reason="需要分析环境（.venv-analysis）")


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


def test_lag_returns_none_when_unit_equals_time():
    """unit == time 时必须返回 None，而不是让 pandas 抛"标签不唯一"。"""
    out = _run(
        """
import importlib.util, json
from pathlib import Path
import pandas as pd

spec = importlib.util.spec_from_file_location("estgen", Path("scripts/estimate_generic.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Ctx:
    def __init__(self, unit, time):
        self.unit, self.time = unit, time

df = pd.DataFrame({"u": [1, 1, 2, 2], "t": [2010, 2011, 2010, 2011], "k": [1.0, 2.0, 3.0, 4.0]})
ok = mod._lag_by_unit_year(Ctx("u", "t"), df, "k", 1)
ok_vals = [None if pd.isna(v) else float(v) for v in ok]
collide = mod._lag_by_unit_year(Ctx("t", "t"), df, "k", 1)
missing = mod._lag_by_unit_year(Ctx("u", "t"), df, "nope", 1)
print(json.dumps({"ok": ok_vals, "collide": collide, "missing": missing}))
"""
    )
    assert out["collide"] is None
    assert out["missing"] is None
    # 正常情形仍应工作：第二期拿到第一期的值
    assert out["ok"][0] is None and out["ok"][1] == 1.0 and out["ok"][2] is None and out["ok"][3] == 3.0


def test_prepare_picks_unit_not_equal_to_time(tmp_path: Path):
    """聚类到年份且没有显式 id 列时，单位列要退到取值最多的固定效应。"""
    csv = tmp_path / "raw.csv"
    rows = ["quality,public,ctrl,firm_id,year"]
    for firm in range(40):
        for year in (2010, 2011):
            rows.append(f"{firm + year % 7}.5,{firm % 2},1.0,{firm},{year}")
    csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    design = tmp_path / "design.json"
    design.write_text(
        json.dumps(
            {
                "kind": "panel",
                "outcome": "quality",
                "key": ["public"],
                "controls": ["ctrl"],
                "fe": ["firm_id"],
                "cluster": "year",
            }
        ),
        encoding="utf-8",
    )
    info_path = tmp_path / "info.json"
    proc = subprocess.run(
        [
            str(ANALYSIS_PY),
            "scripts/prepare_generic.py",
            "--dataset", str(csv),
            "--design", str(design),
            "--out", str(tmp_path / "panel.csv"),
            "--info", str(info_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]

    resolved = json.loads(info_path.read_text(encoding="utf-8"))["resolved"]
    assert resolved["time"] == "year"
    # 关键：单位列不能又落回年份列
    assert resolved["unit"] != resolved["time"]
    assert resolved["unit"] == "firm_id"


def test_rob_words_only_lists_columns_that_ran():
    """摘要里"XX 等检验未改变结论"只能写真正跑成的那些列。"""
    from econlab.report.manuscript_generic import Paper

    class P(Paper):
        def __init__(self):
            pass

        plan = {"t4": [{"label": "基准设定", "kind": "base"}, {"label": "滞后 2 期", "kind": "lag"}]}

    assert P().rob_words() == "滞后 2 期"

    class Q(Paper):
        def __init__(self):
            pass

        plan = {"t4": [{"label": "基准设定", "kind": "base"}]}

    assert Q().rob_words() == ""


def test_fe_labels_use_roles_not_raw_columns():
    """固定效应名要写成人话：个体列叫 f_p_c_id 时，正文与表格都不该出现裸列名。

    表 4 里曾经出现过 ``f_p_c_id固定效应``，因为标签直接取了列名；设计文件里明明
    知道哪一列是个体、哪一列是年份，就该换成"个体固定效应""年份固定效应"。
    """
    from econlab.report.manuscript_generic import Paper

    class P(Paper):
        def __init__(self):
            pass

        plan = {"fe": ["f_p_c_id", "year", "ind"]}
        info = {
            "resolved": {"unit": "f_p_c_id", "time": "year"},
            "labels": {"f_p_c_id": "f_p_c_id", "year": "year", "ind": "ind"},
        }

    p = P()
    assert p.fe_names == "个体、年份、ind"
    assert p.fe_label("f_p_c_id") == "个体固定效应"
    assert p.fe_label("year") == "年份固定效应"
    # 认不出来的维度退回列名，不硬套
    assert p.fe_label("ind") == "ind固定效应"


def test_rob_words_cover_quantile_and_quadratic():
    """分位数回归、平方项也算"稳健性对应什么"，漏了就会在段落里被静默跳过。"""
    from econlab.report.manuscript_generic import ROBUST_WORDS

    assert "quantile" in ROBUST_WORDS
    assert "quadratic" in ROBUST_WORDS
