"""快速任务的「解读 / 分析 / 建议」：每张卡片都必须带上，而且不能是空话。

只测端到端：库里能算出来的东西，卡片文案里必须落到具体数值上。文案由
``scripts/quick_task.py`` 在分析解释器里生成，所以这些用例要真跑一遍。
"""

from __future__ import annotations

import pytest

from econlab import pipeline, quick

pytestmark = pytest.mark.skipif(
    not pipeline.ANALYSIS_PY.exists(), reason="需要分析解释器（pandas）"
)


def _cards(prompt: str) -> list[dict]:
    body = quick.run(prompt, "demo")
    return body["cards"]


@pytest.mark.parametrize(
    "prompt",
    [
        "对这个数据做一个描述性统计",
        "变量之间的相关性",
        "按政策地区分组比较各变量均值",
        "劳动供给对收入对数的影响",
    ],
)
def test_every_card_has_three_part_reading(prompt):
    for card in _cards(prompt):
        rd = card.get("reading")
        assert rd, f"{card['id']} 没有解读文字"
        assert rd["jiedu"].strip(), f"{card['id']} 缺解读"
        assert rd["jianyi"].strip(), f"{card['id']} 缺建议"


def test_summary_reading_mentions_a_real_variable():
    card = _cards("对这个数据做一个描述性统计")[0]
    jiedu = card["reading"]["jiedu"]
    names = [r["var"] for r in card["rows"]]
    assert any(n in jiedu for n in names), jiedu
    # 0/1 变量不能当成"离散度最高"的例子
    assert "家庭编号" not in jiedu


def test_reg_reading_quotes_the_coefficient():
    cards = _cards("劳动供给对收入对数的影响")
    chart = next(c for c in cards if c["kind"] == "chart")
    coef = chart["data"]["terms"][0]["coef"]
    assert f"{coef:.4f}" in chart["reading"]["jiedu"]


def test_group_reading_counts_groups():
    cards = _cards("按政策地区分组比较各变量均值")
    chart = next(c for c in cards if c["kind"] == "chart")
    assert "2 组" in chart["reading"]["jiedu"]
