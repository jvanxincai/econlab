"""保真层门禁测试：每一条都对应现场诊断里的一个真实缺陷。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.study import Study  # noqa: E402
from econlab.writing import SourcePolicy, guard  # noqa: E402


@pytest.fixture
def results_dir(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "T2_c1.json").write_text(json.dumps({
        "terms": {"key": {"coef": 0.193, "se": 0.016, "p": 0.001}},
        "n": 14400,
    }), encoding="utf-8")
    return d


def _paper(body: str, *, banner: str = "演示数据") -> str:
    return f"\\title{{测试}}\n\\author{{econlab \\\\ {banner}}}\n\\begin{{document}}\n{body}\n\\end{{document}}"


def test_clean_paper_passes(results_dir):
    tex = _paper("核心解释变量的系数为 0.193，在 1\\% 的水平上显著。二者存在稳健的正向关联。")
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    assert r["ok"], r["findings"]


def test_placeholder_is_caught(results_dir):
    tex = _paper("本文在若干家庭构成的面板上估计了政策效应。")
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    assert any(f["check"] == "placeholder" and f["severity"] == "high" for f in r["findings"])


def test_inconsistent_number_is_caught(results_dir):
    tex = _paper("基准估计为 0.193。置换检验中实际估计值 0.180 落在右端。")
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    num = [f for f in r["findings"] if f["check"] == "numbers"]
    assert num and "0.180" in num[0]["evidence"]


def test_orphan_citation_is_caught(results_dir):
    tex = _paper(
        "既有研究指出处理时点交错会带来负权重 (Goodman-Bacon, 2021)。"
        "\\begin{thebibliography}{99}\\bibitem{gb2021} Goodman-Bacon, A. (2021). \\end{thebibliography}"
    )
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    assert any(f["check"] == "citations" for f in r["findings"])


def test_fake_author_year_placeholder_is_caught(results_dir):
    """引言里「（作者A，年份）」这类占位式引用必须被门禁拦下（现场硬伤回归）。"""
    tex = _paper(
        "现有文献从知识溢出角度探讨了合作关系（作者A，年份；作者B，年份），"
        "并关注了调节作用（作者C，年份）。但是，现有研究并没有处理这一问题。"
    )
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    citations = [f for f in r["findings"] if f["check"] == "citations"]
    assert citations and any(f["severity"] == "high" for f in citations), r["findings"]
    assert not r["ok"]


def test_legitimate_author_year_not_false_flagged(results_dir):
    """真实的中文作者年份引用不应被误伤。"""
    tex = _paper(
        "刘斐然等（2023）利用联合专利申请刻画了产学研合作。"
        "\\begin{thebibliography}{99}\\bibitem{liu2023} 刘斐然等 (2023). \\end{thebibliography}"
    )
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    assert not any("占位式" in f["message"] for f in r["findings"]), r["findings"]


def test_causal_overreach_without_did(results_dir):
    tex = _paper("机制检验把约 63\\% 的总效应归因于劳动供给渠道。")
    r = guard(tex, results_dir, Study(data_source="synthetic"), plan={})
    assert any(f["check"] == "causal_overreach" for f in r["findings"])


def test_causal_word_allowed_with_did(results_dir):
    tex = _paper("双重差分估计表明政策使收入提高。")
    r = guard(tex, results_dir, Study(data_source="synthetic"), plan={"t7": [{"treat": "试点"}]})
    assert not any(f["check"] == "causal_overreach" for f in r["findings"])


@pytest.mark.parametrize("body", [
    "本文使用双向固定效应模型识别核心关系。",
    "即使控制企业规模，结论仍然成立。",
    "使用该指标衡量企业创新质量。",
    "这使得估计结果更加稳健。",
])
def test_shi_in_non_causal_words_not_flagged(results_dir, body):
    """单字「使」的裸子串匹配曾把「使用/即使/使得」误判为因果越界。"""
    r = guard(_paper(body), results_dir, Study(data_source="synthetic"), plan={})
    assert not any(f["check"] == "causal_overreach" for f in r["findings"]), r["findings"]


@pytest.mark.parametrize("body", [
    "政策使收入显著提高。",
    "合作研发使创新质量提升。",
    "该冲击使得企业成本下降。",
])
def test_shi_as_causal_verb_still_flagged(results_dir, body):
    """作为因果动词的「使/使得」仍须拦截，不能被排除规则放过。"""
    r = guard(_paper(body), results_dir, Study(data_source="synthetic"), plan={})
    assert any(f["check"] == "causal_overreach" for f in r["findings"]), body


# ---- 因果措辞语境豁免：讨论识别条件 / 假说 / 文献转述不是本文的因果断言 ----
@pytest.mark.parametrize("body", [
    r"$\beta_1$ 要被解释为因果效应，需要条件独立假设成立。",
    "把条件相关说成因果效应，是实证研究最常见的过度声明。",
    "假说1：tfp能够促进企业quality提升。",
    "假说2：tfp通过提高roa促进企业quality。",
    "李雪松等（2022）发现，融入外部创新网络显著提升了企业的创新绩效。",
])
def test_causal_words_in_safe_contexts_not_flagged(results_dir, body):
    """识别讨论句/假说命题/带年份归属的文献转述不应判为因果越界。"""
    r = guard(_paper(body), results_dir, Study(data_source="synthetic"), plan={})
    assert not any(f["check"] == "causal_overreach" for f in r["findings"]), (body, r["findings"])


@pytest.mark.parametrize("body", [
    "回归结果显示，合作研发显著促进了企业创新质量。",
    "估计表明该政策降低了企业融资约束。",
])
def test_real_causal_assertion_still_flagged(results_dir, body):
    """实证章节里对本文结果的真实因果断言仍须拦截。"""
    r = guard(_paper(body), results_dir, Study(data_source="synthetic"), plan={})
    assert any(f["check"] == "causal_overreach" for f in r["findings"]), body


def test_banned_engineering_claim(results_dir):
    tex = _paper("本文的贡献在于全部表格与正文数字由同一套结果文件生成。")
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    assert any(f["check"] == "style" and "工程贡献" in f["message"] for f in r["findings"])


def test_demo_banner_required_for_synthetic(results_dir):
    tex = _paper("基准回归结果如下。", banner="")
    r = guard(tex, results_dir, Study(data_source="synthetic"))
    assert any(f["check"] == "demo_banner" for f in r["findings"])


def test_upload_needs_no_banner(results_dir):
    tex = _paper("基准回归结果如下。", banner="")
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    assert not any(f["check"] == "demo_banner" for f in r["findings"])


def test_source_policy_switch():
    syn = SourcePolicy.for_study(Study(data_source="synthetic"))
    up = SourcePolicy.for_study(Study(data_source="upload", has_truth=False))
    assert syn.is_demo and syn.demo_banner
    assert not up.is_demo and not up.demo_banner


# ---- 课程资料规范提醒：变量定义三要素 / 前视偏差 / 组间差异检验（均低危、不阻塞）----
def test_variable_definition_missing_source_is_low_advice(results_dir):
    tex = _paper(
        "\\section{数据与变量}\n\\subsection{变量定义}\n"
        "表列出各变量的定义与口径，因变量为 quality，核心解释变量为 tfp。"
    )
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    vd = [f for f in r["findings"] if f["check"] == "variable_definition"]
    assert vd and any("来源" in f["message"] for f in vd)
    assert all(f["severity"] == "low" for f in vd)
    assert r["ok"]  # 低危提醒不阻塞


def test_variable_definition_complete_passes(results_dir):
    tex = _paper(
        "\\section{数据与变量}\n"
        "数据来自企业数据库，原始文件由作者整理。表列出各变量的定义与构造口径。"
    )
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    assert not any(f["check"] == "variable_definition" for f in r["findings"])


def test_variable_definition_absent_section_skipped(results_dir):
    """两节验收稿没有数据与变量章节，规范提醒不适用。"""
    r = guard(_paper("基准回归结果如下。"), results_dir, Study(data_source="upload", has_truth=False))
    assert not any(f["check"] == "variable_definition" for f in r["findings"])


def test_lookahead_without_timing_is_low_advice(results_dir):
    tex = _paper("机制分析讨论该渠道与企业质量之间的正向关联，传导路径清晰。")
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    la = [f for f in r["findings"] if f["check"] == "lookahead"]
    assert len(la) == 1 and la[0]["severity"] == "low"
    assert r["ok"]


def test_lookahead_with_lag_passes(results_dir):
    tex = _paper("机制检验表明该渠道促进创新，核心解释变量滞后 1 期进入回归。")
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    assert not any(f["check"] == "lookahead" for f in r["findings"])


def test_group_diff_test_missing_is_low_advice(results_dir):
    tex = _paper("异质性分析显示，分样本回归中两组系数明显不同。")
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    gd = [f for f in r["findings"] if f["check"] == "group_diff_test"]
    assert len(gd) == 1 and gd[0]["severity"] == "low"
    assert r["ok"]


def test_group_diff_test_with_interaction_passes(results_dir):
    tex = _paper("异质性分析显示两组系数不同，交互项检验确认组间差异显著。")
    r = guard(tex, results_dir, Study(data_source="upload", has_truth=False))
    assert not any(f["check"] == "group_diff_test" for f in r["findings"])
