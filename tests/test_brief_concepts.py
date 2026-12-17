"""中文经济学概念 -> 英文缩数列的语义桥测试（无 LLM 的规则兜底）。

余额不足/离线时，规则版必须仍能把「全要素生产率→tfp」这类概念认出来，
且不能把时间列/ID列误当核心解释变量（那会静默跑出错误结果，比不识别更糟）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.brief import parse_brief  # noqa: E402

# 模拟英文缩列面板（与用户真实数据同构）
COLUMNS = [
    {"name": "year", "kind": "num", "n_unique": 14, "min": 2000, "max": 2013},
    {"name": "tfp", "kind": "num", "n_unique": 16000},
    {"name": "quality", "kind": "num", "n_unique": 190000},
    {"name": "lnsize", "kind": "num"},
    {"name": "lncapint", "kind": "num"},
    {"name": "lnage", "kind": "num"},
    {"name": "soe", "kind": "bin"},
    {"name": "leverage", "kind": "num"},
    {"name": "roa", "kind": "num"},
    {"name": "HHI", "kind": "num"},
    {"name": "f_p_c_id", "kind": "cat", "role": "fe", "n_unique": 43678},
    {"name": "public", "kind": "bin"},
]
GUESS = {"y": "tfp", "id": "f_p_c_id", "time": "year"}


def _parse(text):
    return parse_brief(text, COLUMNS, GUESS)


def test_chinese_concepts_map_to_english_columns():
    """整句中文描述里所有概念都映射到真实列，零未识别。"""
    r = _parse(
        "以产品质量为被解释变量，全要素生产率为核心解释变量，"
        "控制企业规模和盈利能力，加入企业和年份固定效应，"
        "按产权性质做异质性，用资本深化替换核心解释变量做稳健性，"
        "并检验杠杆率的机制作用。"
    )
    d = r.design
    assert d["outcome"] == "quality"
    assert d["key"] == ["tfp"]
    assert set(d["controls"]) == {"lnsize", "roa"}
    assert set(d["fe"]) == {"f_p_c_id", "year"}
    assert d["mediators"] == ["leverage"]
    assert d["het"] == [{"var": "soe", "mode": "binary"}]
    assert d["robust"] == [{"kind": "replace_key", "var": "lncapint"}]
    assert r.unresolved == []


def test_year_never_becomes_key():
    """模糊匹配曾把 year 误当解释变量；中文概念命中后不能再落到 year。"""
    r = _parse("以全要素生产率为核心解释变量，产品质量为被解释变量。")
    assert r.design["key"] == ["tfp"]
    assert "year" not in r.design["key"]


def test_id_column_never_becomes_key():
    """个体 ID 列不能成为核心解释变量。"""
    r = _parse("以 f_p_c_id 为核心解释变量，产品质量为被解释变量。")
    assert "f_p_c_id" not in r.design["key"]


def test_unknown_concept_still_unresolved():
    """词典里没有的概念仍进未识别，绝不硬凑。"""
    r = _parse("以某个从没听过的指标为核心解释变量，产品质量为被解释变量。")
    assert any(u["field"] == "key" for u in r.unresolved)
