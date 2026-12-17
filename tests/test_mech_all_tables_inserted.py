"""机制章节必须为每条中介链插入三步法表占位符。

回归：早先 `_sec_mech` 只给第一条中介（T6a）写 ``%%T6a%%``，第二条（T6b）
只在正文里"报数"。渲染层却为每条链都建表，于是 verify 判 T6b「已生成但未
插入正文」，build_report.ok=false、网页徽章显示"验核未通过"。

这里用一个最小的 Paper mock 固定这个契约：有几个中介，就要有几个表占位符。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _mech_item(table: str, mediator: str) -> dict:
    return {
        "col": f"{table}_s3",
        "table": table,
        "mediator": mediator,
        "mediator_col": mediator,
        "a": 0.06,
        "se_a": 0.001,
        "b": 0.09,
        "se_b": 0.03,
        "c": 0.048,
        "c_prime": 0.042,
        "indirect": 0.0054,
        "sobel_z": 3.1,
        "sobel_p": 0.002,
        "goodman_z": 3.1,
        "goodman_p": 0.002,
        "aroian_z": 3.1,
        "aroian_p": 0.002,
        "share": 0.11,
        "n": 200000,
        "s1": f"{table}_s1",
        "s2": f"{table}_s2",
        "s3": f"{table}_s3",
    }


def _make_paper(items: list[dict]):
    """最小 Paper：_results 让 has/coef/pv 返回可写进正文的值。"""
    from econlab.report.manuscript_generic import Paper

    class R:
        def __init__(self, specs: set[str]):
            self._specs = specs

        def has(self, spec: str) -> bool:
            return spec in self._specs

        def raw(self, spec: str) -> dict:
            return {"rows": [], "extra": {}} if spec == "T6s" else {}

        def coef(self, spec: str, term: str = "key") -> float:
            return 0.048

        def term(self, spec: str, term: str = "key") -> dict:
            return {"coef": 0.048, "se": 0.005, "p": 0.001}

        def se(self, spec: str, term: str = "key") -> float:
            return 0.005

        def pval(self, spec: str, term: str = "key") -> float:
            return 0.001

        def cited(self, spec: str, term: str = "key", digits: int = 3, stars: bool = True) -> str:
            return "0.048***"

    specs: set[str] = set()
    for it in items:
        specs |= {it["s1"], it["s2"], it["s3"]}

    class P(Paper):
        def __init__(self):
            self.results = R(specs)
            self.info = {"resolved": {"outcome": "quality", "key": ["tfp"]},
                         "labels": {"quality": "产品质量", "tfp": "全要素生产率"}}
            self.plan = {
                "t6": items,
                "outcome": "quality",
                "key": ["tfp"],
                "controls": [],
                "fe": [],
            }
            self.study = None

    return P()


def test_every_mediator_table_gets_a_placeholder():
    """两条中介链 -> 正文必须同时出现 %%T6a%% 与 %%T6b%%。"""
    from econlab.report.manuscript_generic import _sec_mech

    items = [_mech_item("T6a", "roa"), _mech_item("T6b", "lncapint")]
    sec = _sec_mech(_make_paper(items))

    assert "%%T6a%%" in sec, "第一条中介表占位符缺失"
    assert "%%T6b%%" in sec, "第二条中介表占位符缺失 —— 会触发『已生成但未插入正文』"
    # 两条链都要在正文里被点名：第一条在「渠道选择与识别」处，第二条在「再检验一条渠道」处
    assert "中介变量：roa" in sec and "lncapint渠道" in sec


def test_single_mediator_has_only_its_own_placeholder():
    """只有一条中介链时不得凭空出现 T6b 占位符。"""
    from econlab.report.manuscript_generic import _sec_mech

    sec = _sec_mech(_make_paper([_mech_item("T6a", "roa")]))
    assert "%%T6a%%" in sec
    assert "%%T6b%%" not in sec


def test_three_mediators_all_inserted():
    """三条中介链同样逐张插入，规则不硬编码成'两条'。"""
    from econlab.report.manuscript_generic import _sec_mech

    items = [_mech_item(f"T6{c}", m) for c, m in (("a", "m1"), ("b", "m2"), ("c", "m3"))]
    sec = _sec_mech(_make_paper(items))
    for tid in ("T6a", "T6b", "T6c"):
        assert f"%%{tid}%%" in sec, f"{tid} 未插入"
