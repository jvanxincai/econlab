"""中枢调度测试：依赖闭包、意图映射、执行清单。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from econlab.brief import parse_brief
from econlab.orchestrator import COMPONENTS, ORDER, by_table, detect, resolve


def test_detect_full_paper():
    assert detect("做完整实证论文") == list(ORDER)
    assert detect("跑全套分析") == list(ORDER)


def test_detect_single_and_combinations():
    assert detect("只做异质性分析") == ["C3"]
    assert detect("做基准回归和稳健性检验") == ["C1", "C4"]
    assert detect("中介效应检验") == ["C5"]
    assert detect("做 DID 和事件研究") == ["C6"]
    assert detect("没有提到任何分析") == []


def test_dependency_closure():
    # C3/C4/C5 都依赖 C1 基准底座
    assert resolve(components=["C3"]).components == ["C1", "C3"]
    assert resolve(components=["C5"]).components == ["C1", "C5"]
    assert resolve(components=["C2", "C3"]).components == ["C1", "C2", "C3"]
    # C6 自带 DID，不依赖 C1
    assert resolve(components=["C6"]).components == ["C6"]


def test_full_vs_single_mode():
    full = resolve(text="做完整实证论文")
    assert full.mode == "full" and full.components == list(ORDER) and full.skipped == []
    single = resolve(text="只做异质性")
    assert single.mode == "single"
    assert single.components == ["C1", "C3"]
    ids = {s["id"] for s in single.skipped}
    assert {"C7", "C2", "C4", "C5", "C6"} <= ids


def test_design_skips_reason():
    # 未请求的组件进 skipped，原因来自设计里是否配置了对应分析
    plan = resolve(components=["C1"], design={})
    reasons = {s["id"]: s["reason"] for s in plan.skipped}
    assert "分组变量" in reasons["C3"]
    assert "稳健性设定" in reasons["C4"]
    assert "中介变量" in reasons["C5"]
    assert "DID" in reasons["C6"]
    # 显式请求的组件即使设计没配也会执行（由估计层 guard 决定能否产出）
    plan2 = resolve(components=["C5"], design={})
    assert "C5" in plan2.components


def test_invalid_component():
    try:
        resolve(components=["C9"])
    except ValueError:
        pass
    else:
        raise AssertionError("未知组件应报错")


def test_brief_reports_components():
    cols = [{"name": "创新质量", "kind": "num"}, {"name": "合作研发", "kind": "bin"}]
    r = parse_brief("只做异质性分析", cols, {})
    assert r.components == ["C3"]
    assert r.design["components"] == ["C3"]
    r2 = parse_brief("做完整实证论文", cols, {})
    assert r2.components == list(ORDER)


def test_by_table():
    assert by_table("T2_c4") == "C1"
    assert by_table("T3_g1a") == "C3"
    assert by_table("T7_c1") == "C6"
    assert by_table("X9_z") is None


def test_components_have_metadata():
    for cid, comp in COMPONENTS.items():
        assert comp.id == cid
        assert comp.tables and comp.name and comp.keywords
