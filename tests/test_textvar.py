"""文本即变量模块测试：覆盖聚合 JSON 路径、原始文档路径、FE 吸收与交互。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from econlab import textvar


@pytest.fixture
def result_json(tmp_path):
    data = {
        "year_counts": {"2002": 3, "2003": 24, "2004": 531, "2005": 100},
        "topic_year": {
            "贸易救济(反倾销/反补贴/保障措施)": {"2002": 1, "2003": 10, "2004": 100, "2005": 10},
            "关税/税率调整": {"2002": 1, "2003": 5, "2004": 50, "2005": 10},
            "卫生检疫/检验检疫": {"2002": 1, "2003": 9, "2004": 381, "2005": 80},
        },
        "fulltext": {"countries": [["美国", 50], ["欧盟", 30], ["日本", 20]]},
    }
    p = tmp_path / "analysis_results.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


# ------------------------------------------------------------------ 路径 1


def test_from_analysis_result_columns(result_json):
    df = textvar.from_analysis_result(result_json)
    assert list(df["year"]) == [2002, 2003, 2004, 2005]
    for col in ("tvf_docs", "tvf_ln_docs", "tvf_epu", "tvf_topic_hhi", "tvf_country_hhi"):
        assert col in df.columns
    # topic_year 有 3 个主题 → tvf_topic_1..3
    assert all(f"tvf_topic_{i}" in df.columns for i in (1, 2, 3))
    assert df.attrs["topic_labels"]["tvf_topic_1"].startswith("贸易救济")


def test_epu_is_restrictive_topic_share(result_json):
    df = textvar.from_analysis_result(result_json).set_index("year")
    # 2004: (救济100 + 关税50) / 531
    assert df.loc[2004, "tvf_epu"] == pytest.approx(150 / 531)
    # 只含一个主题的 2002：(救济1+关税1)/3
    assert df.loc[2002, "tvf_epu"] == pytest.approx(2 / 3)


def test_log_and_hhi(result_json):
    df = textvar.from_analysis_result(result_json).set_index("year")
    assert df.loc[2004, "tvf_ln_docs"] == pytest.approx(np.log1p(531))
    # countries 50/30/20 → hhi = .25+.09+.04
    assert df.loc[2002, "tvf_country_hhi"] == pytest.approx(0.25 + 0.09 + 0.04)


def test_missing_year_counts_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"topic_counts": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="year_counts"):
        textvar.from_analysis_result(p)


def test_pairs_accepts_list_of_pairs():
    assert textvar._pairs([["美国", 35], ["欧盟", 20]]) == {"美国": 35.0, "欧盟": 20.0}


def test_merge_year_variables_fill_and_prefix(result_json):
    yr = textvar.from_analysis_result(result_json)
    panel = pd.DataFrame({"firm": [1, 1, 2, 2], "year": [2002, 2006, 2003, 2007], "y": [1, 2, 3, 4]})
    merged, added = textvar.merge_year_variables(panel, yr, fill=0.0)
    assert "tvf_docs" in added
    # 2006/2007 不在 JSON → 填 0
    assert merged.loc[merged.year == 2006, "tvf_docs"].iloc[0] == 0.0
    assert merged.loc[merged.year == 2002, "tvf_docs"].iloc[0] == 3.0
    # prefix 避免撞名
    _, added2 = textvar.merge_year_variables(
        panel.assign(tvf_docs=1.0).drop(columns=["tvf_docs"]), yr, prefix="x_"
    )
    assert "x_tvf_docs" in added2


def test_merge_rejects_duplicate_columns(result_json):
    yr = textvar.from_analysis_result(result_json)
    panel = pd.DataFrame({"year": [2002], "tvf_docs": [9]})
    with pytest.raises(ValueError, match="重名"):
        textvar.merge_year_variables(panel, yr)


# ------------------------------------------------------------------ 路径 2


def test_tokenize_en_zh():
    assert "文" in textvar.tokenize("文本分析很有用", bigram=False)  # 中文按单字
    assert "文本" in textvar.tokenize("文本分析很有用", bigram=True)  # 二元含相邻字
    assert "and" in textvar.tokenize("TF-IDF and tfidf", bigram=False)
    assert "tfidf" in textvar.tokenize("TF-IDF and tfidf", bigram=False)


def test_dictionary_score_tone():
    pos = ["增长", "利好"]
    neg = ["下滑", "亏损"]
    df = textvar.dictionary_score(
        ["公司利润增长，前景利好", "公司亏损严重，业绩下滑", "普通公告"],
        pos, neg, bigram=True,
    )
    assert len(df) == 3
    assert df.loc[0, "tvf_tone"] > 0
    assert df.loc[1, "tvf_tone"] < 0
    assert df.loc[2, "tvf_tone"] == 0.0


def test_tfidf_scores_shape_and_idf():
    df = textvar.tfidf_scores(["关税调整关税", "无关文件"], ["关税"], bigram=True)
    assert list(df.columns) == ["tvf_tfidf_关税"]
    # 第一份词频更高 → TF-IDF 更大
    assert df.loc[0, "tvf_tfidf_关税"] > df.loc[1, "tvf_tfidf_关税"]


def test_topic_scores():
    topics = {"贸易": ["反倾销", "关税"], "卫生": ["检疫", "有害生物"]}
    df = textvar.topic_scores(
        ["对进口产品征收反倾销关税", "进出口货物检疫与有害生物"], topics, bigram=True
    )
    assert df.loc[0, "tvf_topic_贸易"] > 0
    assert df.loc[1, "tvf_topic_卫生"] > 0


def test_readability_scores():
    df = textvar.readability_scores(["第一句。第二句。第三句。", "一句话"])
    assert df.loc[0, "tvf_sentences"] == 3
    assert df.loc[1, "tvf_sentences"] == 1
    assert df.loc[0, "tvf_avg_sent_len"] > 0


def test_from_documents_all_blocks():
    df = textvar.from_documents(
        ["利润增长，前景利好", "亏损下滑"],
        positive=["增长", "利好"], negative=["亏损", "下滑"],
        tfidf_terms=["利润"], topics={"贸易": ["关税"]},
    )
    assert {"tvf_tone", "tvf_tfidf_利润", "tvf_topic_贸易", "tvf_chars"} <= set(df.columns)


def test_from_documents_requires_a_metric():
    # readability 默认开启也算一种指标，显式关掉后无词典/TF-IDF/主题才报错。
    with pytest.raises(ValueError):
        textvar.from_documents(["文本"], positive=[], negative=[], readability=False)


# ------------------------------------------------------------------ 计量接线


def test_check_absorption_detects_year_only_column():
    panel = pd.DataFrame({
        "firm": [1, 1, 2, 2, 3, 3],
        "year": [2002, 2003, 2002, 2003, 2002, 2003],
        "tvf_epu": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2],  # 完全由 year 决定
        "soe": [1, 1, 0, 0, 1, 1],  # 由 firm 决定
    })
    warned = textvar.check_absorption(panel, ["tvf_epu", "soe"], fe=["firm", "year"])
    assert "tvf_epu" in warned
    assert "soe" not in warned
    # 去掉年份 FE 后不报警
    assert textvar.check_absorption(panel, ["tvf_epu"], fe=["firm"]) == {}


def test_add_exposure_interaction_survives_year_fe():
    panel = pd.DataFrame({
        "firm": [1, 1, 2, 2, 3, 3],
        "year": [2002, 2003, 2002, 2003, 2002, 2003],
        "tvf_epu": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2],
        "soe": [1, 1, 0, 0, 1, 1],
    })
    new, name = textvar.add_exposure_interaction(panel, "tvf_epu", "soe")
    assert name == "tvf_epu_x_soe"
    # 全局中心化后，同一年不同 soe 取值不同 → 不再被年份 FE 吸收，也非零列。
    assert new[name].abs().max() > 1e-6
    assert new.groupby("year")[name].nunique().max() > 1
    assert textvar.check_absorption(new, [name], fe=["firm", "year"]) == {}


def test_absorption_not_fooled_by_float_noise():
    # 按年中心化遗留的 1e-17 噪声不能把常数列误判为可变列。
    panel = pd.DataFrame({
        "year": [2002, 2002, 2003, 2003],
        "x": [-1.4e-17, -2.8e-17, 0.0, 1.4e-17],
    })
    assert "x" in textvar.check_absorption(panel, ["x"], fe=["year"])


def test_add_exposure_interaction_missing_col():
    panel = pd.DataFrame({"year": [2002], "x": [1.0]})
    with pytest.raises(ValueError, match="不存在"):
        textvar.add_exposure_interaction(panel, "x", "nope")


def test_to_panel_variable_definition_table(result_json):
    yr = textvar.from_analysis_result(result_json)
    t = textvar.to_panel(yr)
    assert {"Variable", "Definition", "Source"} <= set(t.columns)
    assert "tvf_epu" in set(t["Variable"])
    # 主题编号列用 attrs 里的中文标签补定义，而不是裸列名。
    row = t[t["Variable"] == "tvf_topic_1"].iloc[0]
    assert "贸易救济" in row["Definition"]
    assert "topic_year" in row["Source"]
