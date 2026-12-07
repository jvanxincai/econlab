"""文字研究简述 -> 研究设计的解析测试。

覆盖变量角色、分析意图、列强校验、未识别项与多分类分组，
以及"绝不编造列名"这条底线。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.brief import parse_brief  # noqa: E402
from econlab.design import Design  # noqa: E402

COLUMNS = [
    {"name": "创新质量", "kind": "num"},
    {"name": "合作研发", "kind": "bin"},
    {"name": "企业规模", "kind": "num"},
    {"name": "企业年龄", "kind": "num"},
    {"name": "企业编号", "kind": "cat", "role": "fe", "n_unique": 2500},
    {"name": "年份", "kind": "cat", "role": "fe", "n_unique": 10},
    {"name": "地区", "kind": "text", "values": ["东部", "中部", "西部"]},
    {"name": "合作广度", "kind": "num"},
    {"name": "研发人员占比", "kind": "num"},
    {"name": "同行合作均值", "kind": "num"},
    {"name": "试点企业", "kind": "bin"},
]
GUESS = {"y": "创新质量", "id": "企业编号", "time": "年份"}


def parse(text: str):
    return parse_brief(text, COLUMNS, GUESS)


def test_all_roles_and_intents():
    text = (
        "以创新质量为被解释变量，合作研发为核心解释变量，控制企业规模和企业年龄，"
        "企业固定效应和年份固定效应，聚类到企业编号。"
        "做基准回归和按东中西部划分的异质性，"
        "用合作广度替换核心解释变量的方法做稳健性检验，"
        "另外做中介效应，中介变量是研发人员占比。"
    )
    r = parse(text)
    d = r.design
    assert d["outcome"] == "创新质量"
    assert d["key"] == ["合作研发"]          # 替换用的合作广度不能混进核心解释变量
    assert d["controls"] == ["企业规模", "企业年龄"]
    assert set(d["fe"]) == {"企业编号", "年份"}
    assert d["cluster"] == "企业编号"
    assert d["mediators"] == ["研发人员占比"]
    assert d["het"] == [{"var": "地区", "mode": "values", "values": ["东部", "中部", "西部"]}]
    assert d["robust"] == [{"kind": "replace_key", "var": "合作广度"}]
    assert r.unresolved == []
    assert Design.from_dict(d).validate() == []


def test_iv_winsor_lag():
    text = "以创新质量为因变量，合作研发为核心解释变量，用同行合作均值作为工具变量做2SLS，对因变量做1%/99%缩尾，核心变量滞后1期。"
    r = parse(text)
    kinds = {item["kind"]: item for item in r.design["robust"]}
    assert kinds["iv"]["var"] == "同行合作均值"
    assert kinds["winsor"]["kind"] == "winsor"
    assert kinds["lag"]["order"] == 1
    assert r.unresolved == []


def test_did_treat_and_year():
    text = "以创新质量为被解释变量，合作研发为核心解释变量，做双重差分，以试点企业为处理组，政策实施年份2013年。"
    r = parse(text)
    assert r.design["did"] == {"enabled": True, "treat": "试点企业", "policy_year": 2013}
    assert r.unresolved == []


def test_mediator_phrase_order():
    """「X的中介作用」里名字在关键词前面，不能把整句当成列名。"""
    r = parse("检验研发人员占比的中介作用，以创新质量为因变量，合作研发为解释变量。")
    assert r.design["mediators"] == ["研发人员占比"]
    assert r.unresolved == []


def test_unknown_column_never_invented():
    r = parse("以创新质量为被解释变量，某个不存在的变量为核心解释变量。")
    assert r.design["key"] != ["某个不存在的变量"]
    assert any(u["field"] == "key" and "不存在" in u["value"] for u in r.unresolved)


def test_multi_group_needs_real_values():
    """没有取值画像时，多分类分组宁可标未识别，也不硬凑一组。"""
    cols = [c for c in COLUMNS if c["name"] != "地区"]
    r = parse_brief("按东中西部划分做异质性", cols, GUESS)
    assert r.design["het"] == []
    assert any(u["field"] == "het" for u in r.unresolved)


def test_empty_input():
    r = parse("")
    assert r.design == {}
    assert r.warnings
