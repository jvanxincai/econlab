"""文本即变量（text-as-variable）：把非结构化文本转成可进入回归的数值列。

课程资料（金融大数据分析·第三/四讲）给出的文本指标谱系里，能落到本项目的是四类：

* 词典法（Dictionary based）：正/负语调、可读性/复杂性、前瞻性、企业文化、EPU；
* 词频与 TF-IDF：关键词强度、相似度（财报可比性、创新）；
* 主题模型：LDA 主题占比（课程用 jieba + gensim / sklearn）；
* 文本长度与结构：句数、词数、平均句长（第三讲"文本复杂度"）。

本模块提供两条输入路径，都是确定性的、离线的、不花任何 LLM 余额：

1. :func:`from_analysis_result` —— 直接从一份**已完成的文本分析结果 JSON**
   （形如课程附带的 ``analysis_results.json``：按年计数、按主题计数、词频、国家分布）
   构造年度面板变量。这是"文本已经被别人分析过、我们只把结果当变量"的情形。
2. :func:`from_documents` —— 从一列**原始文本**出发，用词典/TF-IDF/主题命中/长度
   生成文档级变量。分词用纯 Python 实现（ regimes: 英文按词、中文按字或二元），
   不引入 jieba/gensim 依赖，保证离线可跑、结果可复现。

关键计量约束：年度宏观变量（如某年 EPU 指数）在"企业固定效应 + 年份固定效应"
的设定里会被年份 FE 完全吸收。模块用 :func:`check_absorption` 显式报警，并提供
:func:`add_exposure_interaction` 生成"年度变量 × 企业暴露度"的交互项——这样变量
随企业横截面变化，不再被年份 FE 吃掉，也是 EPU 文献的标准做法。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# 课程第四讲点名的词典型指标，作为默认变量名前缀（中文标签在 to_panel 里给）。
DEFAULT_STOPWORDS = set(
    "的 了 和 是 在 也 就 都 而 及 与 或 一个 一种 我们 你们 他们 这 那 之 于 对 中 为".split()
)


# --------------------------------------------------------------------- 路径 1：聚合结果 JSON


def _read_json(source: str | Path | dict) -> dict:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def _pairs(obj: Any) -> dict[str, float]:
    """把 ``{"k": v}`` 与 ``[["k", v], ...]`` 两种计数形态统一成 dict。"""
    if isinstance(obj, dict):
        return {str(k): float(v) for k, v in obj.items()}
    out: dict[str, float] = {}
    for row in obj or []:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            out[str(row[0])] = float(row[1])
    return out


def from_analysis_result(
    source: str | Path | dict,
    *,
    year_col: str = "year",
    epi_topics: Iterable[str] | None = None,
) -> pd.DataFrame:
    """把一份文本分析结果 JSON 转成"年度文本变量"面板。

    产出列（都带 ``tvf_`` 前缀，避免和用户自己的列撞名）：

    ``year``
        年份。
    ``tvf_docs`` / ``tvf_ln_docs``
        当年政策/文本数量及其对数——"政策密度"代理。
    ``tvf_epu``
        经济政策不确定性代理：当年"贸易救济 + 关税调整 + 出口管制"类文本占比
        （0~1）。``epi_topics`` 可覆盖这个主题集合。
    ``tvf_topic_<i>``
        ``topic_year`` 里每个主题的当年计数（列名按出现顺序编号，标签另存）。
    ``tvf_topic_hhi``
        当年主题集中度 HHI，衡量政策注意力是分散还是集中。
    ``tvf_country_hhi``
        ``fulltext.countries`` 的国家分布集中度（全文语料结构，不随年变，作为常量列）。

    缺失年份（JSON 没覆盖）不补零，返回的行只含 JSON 里出现的年份；合并到企业
    面板时由 :func:`merge_year_variables` 决定缺失年份如何填充。
    """
    data = _read_json(source)
    year_counts = _pairs(data.get("year_counts"))
    if not year_counts:
        raise ValueError("分析结果 JSON 缺少 year_counts，无法构造年度变量")

    topic_year = data.get("topic_year") or {}
    if epi_topics is None:
        # 第四讲 EPU（Economic Policy Uncertainty）对应的限制性政策主题。
        epi_topics = [
            t for t in topic_year
            if any(k in t for k in ("救济", "关税", "出口管制", "反倾销"))
        ]
    epi_topics = list(epi_topics)

    rows: list[dict[str, Any]] = []
    years = sorted(int(y) for y in year_counts)
    for y in years:
        key = str(y)
        total = float(year_counts.get(key, 0.0))
        rec: dict[str, Any] = {
            year_col: y,
            "tvf_docs": total,
            "tvf_ln_docs": math.log1p(total),
        }
        epi = 0.0
        for i, (topic, by_year) in enumerate(topic_year.items(), start=1):
            if not isinstance(by_year, dict):
                continue
            cnt = float(by_year.get(key, 0.0))
            rec[f"tvf_topic_{i}"] = cnt
            if topic in epi_topics:
                epi += cnt
        rec["tvf_epu"] = (epi / total) if total > 0 else 0.0
        shares = [
            (float(rec.get(f"tvf_topic_{i}", 0.0)) / total)
            for i in range(1, len(topic_year) + 1)
        ] if total > 0 else []
        rec["tvf_topic_hhi"] = float(sum(s * s for s in shares)) if shares else 0.0
        rows.append(rec)

    out = pd.DataFrame(rows)
    countries = _pairs((data.get("fulltext") or {}).get("countries"))
    out["tvf_country_hhi"] = _hhi(countries)
    # 主题编号→中文标签，供论文变量定义表使用。
    out.attrs["topic_labels"] = {f"tvf_topic_{i}": t for i, t in enumerate(topic_year, start=1)}
    out.attrs["epu_topics"] = epi_topics
    out.attrs["source_keys"] = sorted(data.keys())
    return out


def _hhi(counts: dict[str, float]) -> float:
    total = sum(counts.values())
    return float(sum((v / total) ** 2 for v in counts.values())) if total > 0 else 0.0


def merge_year_variables(
    panel: pd.DataFrame,
    year_vars: pd.DataFrame,
    *,
    year_col: str = "year",
    fill: float | None = 0.0,
    prefix: str = "",
) -> tuple[pd.DataFrame, list[str]]:
    """把年度文本变量按年份左连接到企业面板。

    ``fill`` 默认为 0，表示"该年没有检索到相关文本"；设为 ``None`` 则保留 NaN，
    交给回归层按缺失值丢弃。返回 (合并后的面板, 新增列名列表)。
    """
    duplicate = [c for c in year_vars.columns if c != year_col and c in panel.columns]
    if duplicate:
        raise ValueError(f"文本变量与面板列重名：{duplicate}；请用 prefix 区分")
    prefixed = year_vars.rename(columns={
        c: f"{prefix}{c}" for c in year_vars.columns if c != year_col
    })
    merged = panel.merge(prefixed, on=year_col, how="left")
    added = [c for c in prefixed.columns if c != year_col]
    if fill is not None:
        merged[added] = merged[added].fillna(fill)
    return merged, added


# --------------------------------------------------------------------- 路径 2：原始文档


def tokenize(text: str, *, lang: str = "auto", bigram: bool = False) -> list[str]:
    """轻量分词：英文按词，中文按单字（可选相邻二元），零第三方依赖。

    课程第三讲用 jieba 的精确模式；这里不追求分词精度，只保证文本→词的映射是
    确定且可解释的——做变量时"词典命中"依赖的是词典本身，分词器一致即可复现。
    """
    text = str(text or "")
    toks: list[str] = []
    for chunk in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9]*|\d+", text):
        if re.match(r"^[\u4e00-\u9fff]+$", chunk) and lang in ("auto", "zh"):
            chars = list(chunk)
            if bigram:
                toks.extend(chars)
                toks.extend("".join(pair) for pair in zip(chars, chars[1:]))
            else:
                toks.extend(chars)
        else:
            toks.append(chunk.lower())
    return [t for t in toks if t and t not in DEFAULT_STOPWORDS]


def dictionary_score(
    texts: Iterable[str],
    positive: Iterable[str],
    negative: Iterable[str],
    *,
    bigram: bool = True,
) -> pd.DataFrame:
    """词典法语调指标（第四讲 2.1 语调、3.1 Dictionary based）。

    返回三列：``tvf_pos``（正面词占比）、``tvf_neg``（负面词占比）、
    ``tvf_tone``（净语调 = (pos - neg) / (pos + neg)，无命中记 0）。占比的分母是
    文档总词数，因此长文本与短文本可比。
    """
    pos, neg = set(positive), set(negative)
    rows = []
    for text in texts:
        toks = tokenize(text, bigram=bigram)
        n = max(len(toks), 1)
        p = sum(t in pos for t in toks)
        q = sum(t in neg for t in toks)
        rows.append({
            "tvf_pos": p / n,
            "tvf_neg": q / n,
            "tvf_tone": (p - q) / (p + q) if (p + q) else 0.0,
        })
    return pd.DataFrame(rows)


def tfidf_scores(
    texts: Iterable[str],
    terms: Iterable[str],
    *,
    bigram: bool = True,
) -> pd.DataFrame:
    """TF-IDF 关键词强度（第三讲 2.2 TF-IDF 加权）。

    对每个目标词返回一列 ``tvf_tfidf_<term>``：tf = 词频/文档词数，
    idf = log(N / (1 + 含该词的文档数)) + 1（平滑）。这是"相似度/关键词强度"
    类变量的最小可复现实现。
    """
    docs = [tokenize(t, bigram=bigram) for t in texts]
    n = len(docs)
    if n == 0:
        return pd.DataFrame()
    terms = list(dict.fromkeys(terms))
    out: dict[str, list[float]] = {}
    for term in terms:
        dfreq = sum(term in d for d in docs)
        idf = math.log(n / (1 + dfreq)) + 1
        out[f"tvf_tfidf_{term}"] = [
            (d.count(term) / max(len(d), 1)) * idf for d in docs
        ]
    return pd.DataFrame(out)


def topic_scores(
    texts: Iterable[str],
    topics: dict[str, Iterable[str]],
    *,
    bigram: bool = True,
) -> pd.DataFrame:
    """词典式主题占比（LDA 的轻量替身，第四讲 LDA/主题指标）。

    ``topics`` 是"主题名 → 关键词表"。每个主题返回 ``tvf_topic_<name>`` =
    命中该主题词典的词数 / 文档总词数。适合在没有训练语料时快速构造主题暴露度。
    """
    rows = []
    for text in texts:
        toks = tokenize(text, bigram=bigram)
        n = max(len(toks), 1)
        s = set(toks)
        rows.append({
            f"tvf_topic_{name}": len(s & set(words)) / n
            for name, words in topics.items()
        })
    return pd.DataFrame(rows)


def from_documents(
    texts: Iterable[str],
    *,
    positive: Iterable[str] = (),
    negative: Iterable[str] = (),
    tfidf_terms: Iterable[str] = (),
    topics: dict[str, Iterable[str]] | None = None,
    readability: bool = True,
    bigram: bool = True,
) -> pd.DataFrame:
    """把一列原始文本转成文档级变量矩阵，一次性调用上面各方法并横向拼接。"""
    blocks: list[pd.DataFrame] = []
    if positive or negative:
        blocks.append(dictionary_score(texts, positive, negative, bigram=bigram))
    if tfidf_terms:
        blocks.append(tfidf_scores(texts, tfidf_terms, bigram=bigram))
    if topics:
        blocks.append(topic_scores(texts, topics, bigram=bigram))
    if readability:
        blocks.append(readability_scores(texts))
    if not blocks:
        raise ValueError("from_documents 至少需要一种指标：词典 / TF-IDF / 主题 / 可读性")
    return pd.concat(blocks, axis=1)


def readability_scores(texts: Iterable[str]) -> pd.DataFrame:
    """文本复杂度（第三讲 1.1）：字符数、句数、平均句长。"""
    rows = []
    for text in texts:
        s = str(text or "")
        sentences = [p for p in re.split(r"[。！？!?；;\n]+", s) if p.strip()]
        chars = len(re.sub(r"\s+", "", s))
        rows.append({
            "tvf_chars": chars,
            "tvf_sentences": len(sentences),
            "tvf_avg_sent_len": chars / max(len(sentences), 1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- 计量接线


def check_absorption(
    panel: pd.DataFrame,
    columns: Iterable[str],
    fe: Iterable[str],
    *,
    year_col: str = "year",
) -> dict[str, str]:
    """检测年度变量是否会被年份固定效应吸收。

    "只随年份变化"的列的取值由 year 唯一决定；一旦设定里含 year FE，它们在主回归
    里系数为 0 或被共线剔除。返回 ``{列名: 警示语}``，供写作层/前端提示。
    """
    has_year_fe = year_col in set(fe)
    out: dict[str, str] = {}
    if not has_year_fe:
        return out
    for col in columns:
        if col not in panel.columns:
            continue
        # 每个年份里取值恒定 → 该列完全由年份决定。用极差而非 nunique，
        # 避免浮点噪声（如按年中心化后的 1e-17）把一个常数列误判成可变列。
        span = panel.groupby(year_col)[col].agg(lambda s: s.max() - s.min())
        if len(span) and float(span.max()) < 1e-9:
            out[col] = (
                f"{col} 只随 {year_col} 变化，会被年份固定效应完全吸收；"
                f"请改用 add_exposure_interaction 生成交互项，或去掉年份 FE。"
            )
    return out


def add_exposure_interaction(
    panel: pd.DataFrame,
    column: str,
    exposure: str,
    *,
    center: bool = True,
    out_col: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """构造"年度文本变量 × 企业暴露度"交互项，绕开年份 FE 吸收。

    ``center=True`` 时先把年度变量减去**全样本均值**（不是年均值——对只随年份
    变化的变量按年中心化会得到恒零列，被固定效应回归整列剔除）。这样交互项=
    (年度文本变量 − 样本均值) × 企业暴露度，在同一年内随企业横截面变化，
    因而不会被年份 FE 吸收。返回 (新面板, 交互项列名)。
    """
    if column not in panel.columns or exposure not in panel.columns:
        raise ValueError(f"交互所需列不存在：{column} / {exposure}")
    name = out_col or f"{column}_x_{exposure}"
    base = panel[column].astype(float)
    if center:
        base = base - float(base.mean())
    panel = panel.copy()
    panel[name] = base * panel[exposure].astype(float)
    return panel, name


def to_panel(
    year_vars: pd.DataFrame,
    *,
    labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """生成变量定义表（Variable / Definition / Source），供论文"数据与变量"章节。"""
    default = {
        "tvf_docs": ("当年政策文本数量", "文本分析结果 JSON·year_counts"),
        "tvf_ln_docs": ("政策文本数量的对数", "tvf_docs 取自然对数"),
        "tvf_epu": ("经济政策不确定性指数（限制性主题占比，0~1）", "topic_year 中救济/关税/出口管制主题计数 ÷ 当年文件数"),
        "tvf_topic_hhi": ("政策主题集中度 HHI", "各主题当年占比的平方和"),
        "tvf_country_hhi": ("文本涉及国家分布集中度 HHI", "fulltext.countries 占比平方和"),
    }
    if labels:
        for k, v in labels.items():
            default.setdefault(k, (v, "文本分析结果 JSON"))
    # from_analysis_result 把主题编号→中文标签存在 attrs 里，用它补 tvf_topic_i 的定义。
    for col, label in (year_vars.attrs.get("topic_labels") or {}).items():
        default.setdefault(col, (f"{label}主题当年文本计数", "文本分析结果 JSON·topic_year"))
    rows = [
        {"Variable": col, "Definition": default.get(col, (col, "文本分析结果 JSON"))[0],
         "Source": default.get(col, (col, ""))[1]}
        for col in year_vars.columns if col != "year"
    ]
    return pd.DataFrame(rows)
