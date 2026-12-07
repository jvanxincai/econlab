"""B 定位写作层集成测试：来源切换、演示标注、缺口链、章节切分。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.study import Study  # noqa: E402
from econlab.writing import SourcePolicy  # noqa: E402
from econlab.writing.integrate import split_abstract, split_sections  # noqa: E402


def test_source_policy_synthetic_demo():
    p = SourcePolicy.for_study(Study(data_source="synthetic", has_truth=False))
    assert p.is_demo and "演示数据" in p.demo_banner
    assert "合成面板" in p.data_note


def test_source_policy_upload():
    p = SourcePolicy.for_study(Study(data_source="upload", has_truth=False))
    assert not p.is_demo and p.demo_banner == ""
    assert "作者提供" in p.data_note


def test_study_tagline_has_demo_banner():
    s = Study(data_source="synthetic", has_truth=True, truth_att=0.189)
    assert "演示数据" in s.tagline
    up = Study(data_source="upload", has_truth=False)
    assert "演示数据" not in up.tagline


def test_split_sections():
    tex = (
        "\\begin{document}\n"
        "\\begin{abstract}\n摘要正文。\n\\end{abstract}\n"
        "\\section{引言}\n引言正文。\n"
        "\\section{文献述评}\n文献正文。\n"
        "\\section{结论}\n结论正文。\n"
        "\\end{document}"
    )
    secs = split_sections(tex)
    assert set(secs) == {"引言", "文献述评", "结论"}
    assert "引言正文" in tex[secs["引言"][0]:secs["引言"][1]]
    abstract = split_abstract(tex)
    assert abstract and "摘要正文" in tex[abstract[0]:abstract[1]]


def test_writer_preserves_numbers(monkeypatch):
    """数字保真：模型改动三位小数时必须回退。"""
    from econlab.writing.writer import _numbers

    assert _numbers("系数 0.252，样本 25\\,000，显著 1\\%") == ["0.252"]
    assert _numbers("系数 0.253") == ["0.253"]


def test_gap_chain_markers():
    """文献述评必须含缺口标记与本文切入标记。"""
    from econlab.writing.contracts import GAP_CHAIN_MARKERS

    assert any(m in ("研究缺口尚未解决") for m in GAP_CHAIN_MARKERS[:4])
    assert "本文" in GAP_CHAIN_MARKERS[4:]
