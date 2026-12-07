"""上传数据的 DID 处理组猜测：单位内恒定的 0/1 属性列不是政策分组。

两层：
1. `datasets._public` 是上传数据的统一出口，历史 meta 按内容哈希缓存，只改
   inspect_data.py 对已经传过的文件不生效，所以这里兜一道；
2. `_guess` 本身要真的不再猜错，这一层得在分析解释器里跑（那里才有 pandas）。
"""

from __future__ import annotations

import json
import subprocess

import pytest

from econlab import datasets, pipeline


def test_policy_treat_name_hints():
    for name in ("treat", "policy_area", "政策试点", "试点企业", "处理组", "DID_treat"):
        assert datasets._is_policy_treat(name)
    for name in ("soe", "public", "国有企业", "东部", "urban"):
        assert not datasets._is_policy_treat(name)


def test_sanitize_guess_drops_attribute_treatment():
    """旧画像把 soe 当处理组、把年份中位数 2007 当政策年，出口必须全部作废。"""
    meta = {
        "guess": {
            "treat": "soe",
            "shock_year": 2007,
            "controls": ["tfp", "public"],
            "panel": {"years": [2000, 2013]},
        },
        "columns": [{"name": "soe", "kind": "bin"}],
    }
    guess = datasets._public(meta, "a" * 64)["guess"]
    assert guess["treat"] is None
    assert guess["shock_year"] is None
    assert "soe" in guess["controls"]  # 降级后还回控制变量


def test_sanitize_keeps_named_treatment_but_drops_guessed_year():
    meta = {"guess": {"treat": "政策试点", "shock_year": 2013, "controls": []}}
    guess = datasets._public(meta, "b" * 64)["guess"]
    assert guess["treat"] == "政策试点"
    assert guess["shock_year"] is None  # 没有 inferred 标记的旧值一律作废
    meta["guess"]["shock_year_source"] = "inferred"
    assert datasets._public(meta, "b" * 64)["guess"]["shock_year"] == 2013


@pytest.mark.skipif(not pipeline.ANALYSIS_PY.exists(), reason="需要分析解释器（pandas）")
def test_inspect_guess_needs_policy_semantics():
    code = r"""
import json, sys
sys.path.insert(0, "scripts")
import pandas as pd
import inspect_data as idp

rows = []
for i in range(1, 41):
    for yr in (2000, 2001, 2002, 2013):
        rows.append({"firm": i, "year": yr, "soe": i % 3 == 0,
                     "public": i % 5 == 0, "y": 1.0 + i / 100 + yr / 10000,
                     "tfp": 2.0 + i / 50})
df = pd.DataFrame(rows)
out = {}
for col in (None, "政策试点"):
    d = df.copy()
    if col:
        d[col] = d["soe"].astype(int)
    g = idp._guess(d, idp._profile(d))
    out[col or "none"] = {
        "treat": g["treat"], "shock_year": g["shock_year"],
        "source": g["shock_year_source"], "stable": g["stable_binary"],
        "candidates": g["treat_candidates"],
    }
print(json.dumps(out, ensure_ascii=False))
"""
    proc = subprocess.run(
        [str(pipeline.ANALYSIS_PY), "-c", code],
        cwd=str(pipeline.ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    plain, named = out["none"], out["政策试点"]
    assert plain["treat"] is None and plain["shock_year"] is None
    assert "soe" in plain["stable"] and "public" in plain["stable"]
    assert plain["source"] == "none"
    assert named["treat"] == "政策试点" and "政策试点" in named["candidates"]
    # treat 是单位属性、全期都有观测时，政策年只能由研究者给出，不能按中位数猜
    assert named["shock_year"] is None
