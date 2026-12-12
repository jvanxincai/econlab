"""正文观点归属核验 + 中文主题英译测试：全部 mock，不依赖网络/LLM。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from econlab.literature import (  # noqa: E402
    BibEntry,
    extract_citation_claims,
    parse_bibliography,
    translate_topic,
    translate_topics,
    verify_attribution,
)
from econlab.literature.attribution import (  # noqa: E402
    SUPPORTED,
    UNDETERMINED,
    UNSUPPORTED,
    _parse_verdict,
    judge_claim,
)

# ---------------------------------------------------------------------------
# 中文主题英译
# ---------------------------------------------------------------------------


def test_translate_topic_core_terms():
    assert translate_topic("合作研发") == "collaborative R&D"
    assert "innovation quality" in translate_topic("创新质量")
    assert "university-industry collaboration" in translate_topic("产学研合作")


def test_translate_topic_long_term_first():
    """长术语优先匹配，避免「产学研」抢先替换掉「产学研合作」。"""
    out = translate_topic("产学研合作与企业创新质量")
    assert "university-industry collaboration" in out
    assert "innovation quality" in out
    assert "产学研合作" not in out


def test_translate_topic_mixed_and_unknown():
    out = translate_topic("合作研发、创新质量、固定效应")
    assert "collaborative R&D" in out
    inno = translate_topic("创新质量")
    assert "innovation quality" in inno
    # 未命中术语保留原文
    assert "未知词" in translate_topic("未知主题 未知词")


def test_translate_topics_dedupe():
    out = translate_topics(["合作研发", "合作研发", "创新质量"])
    assert len(out) == 2
    assert "collaborative R&D" in out
    assert "innovation quality" in out


# ---------------------------------------------------------------------------
# 正文引用句抽取
# ---------------------------------------------------------------------------

SAMPLE_TEX = r"""\section{引言}
已有研究发现合作研发能够提升企业创新质量\cite{cohen1990,griliches1979}。
另一支文献强调吸收能力的关键作用\cite{cohen1990}。

\section{文献述评}
张三（2020）指出融资约束抑制创新\cite{zhangsan2020}。

\begin{thebibliography}{99}
\bibitem{cohen1990} Cohen (1990). Absorptive capacity. \emph{ASQ}.
\end{thebibliography}
"""


def test_extract_citation_claims_splits_multi_key():
    from econlab.literature.attribution import extract_citation_claims

    claims = extract_citation_claims(SAMPLE_TEX)
    keys = [c.key for c in claims]
    # 多 key 的 cite 应拆成两条
    assert keys.count("cohen1990") >= 1
    assert "griliches1979" in keys
    # 句子不应含 bibitem 内容
    assert all("bibitem" not in c.sentence for c in claims)


def test_extract_claims_carries_section():
    claims = extract_citation_claims(SAMPLE_TEX)
    cohen = [c for c in claims if c.key == "cohen1990"]
    assert cohen
    assert all(c.section == "引言" for c in cohen)


# ---------------------------------------------------------------------------
# LLM 判定解析与降级
# ---------------------------------------------------------------------------


def test_parse_verdict_json():
    v, reason = _parse_verdict('{"verdict": "supported", "reason": "摘要明确提到该机制"}')
    assert v == SUPPORTED
    assert "机制" in reason


def test_parse_verdict_tolerant_of_wrapping():
    v, reason = _parse_verdict('好的，判定如下：\n{"verdict":"unsupported","reason":"摘要结论相反"}\n以上。')
    assert v == UNSUPPORTED


def test_parse_verdict_never_guesses():
    for bad in ["", "not json", '{"verdict":"maybe","reason":"x"}', '{"reason":"x"}']:
        v, _ = _parse_verdict(bad)
        assert v == "undetermined"


def test_judge_claim_no_abstract_is_undetermined():
    r = judge_claim("观点句", "标题", "", llm=lambda p: '{"verdict":"supported","reason":"x"}')
    assert r["verdict"] == "undetermined"
    assert "无法判定" in r["reason"]


def test_judge_claim_no_llm_is_undetermined():
    r = judge_claim("观点句", "标题", "摘要内容", llm=None)
    assert r["verdict"] == "undetermined"
    assert "人工" in r["reason"]


# ---------------------------------------------------------------------------
# 主流程：检索内容 → 核验 → 报告
# ---------------------------------------------------------------------------

class FakeClient:
    def __init__(self, works: dict[str, list[dict]] = None):
        self.works = works or {}

    def get_json(self, url, headers, timeout):
        from urllib.parse import parse_qs, urlparse
        q = parse_qs(urlparse(url).query)
        topic = (q.get("search") or [""])[0]
        return {"results": self.works.get(topic, [])}


def _work(title, abstract_words):
    inv = {w: [i] for i, w in enumerate(abstract_words.split())}
    return {"display_name": title, "abstract_inverted_index": inv}


def test_verify_attribution_full_pipeline():
    from econlab.literature import BibEntry, verify_attribution

    title = "Absorptive capacity: A new perspective on learning and innovation"
    tex = (
        r"\section{理论} 吸收能力理论指出，企业识别、消化并应用外部知识的能力决定创新产出\cite{cohen1990}。"
        r"\begin{thebibliography}{99}\end{thebibliography}"
    )
    entry = BibEntry(key="cohen1990", title=title, authors=["Cohen"], year="1990")
    client = FakeClient({title: [_work(title, "absorptive capacity learning innovation external knowledge")]})

    def llm(prompt):
        assert "吸收能力" in prompt or "cohen" in prompt.lower() or "Absorptive" in prompt
        return '{"verdict":"supported","reason":"摘要明确提到吸收能力与知识学习"}'

    report = verify_attribution(tex, [entry], client=client, llm=llm, auto_llm=False)
    assert report.summary["total"] == 1
    assert report.summary["supported"] == 1
    r = report.results[0]
    assert r["key"] == "cohen1990"
    assert r["verdict"] == "supported"
    assert "摘要" in r["reason"]


def test_verify_attribution_undetermined_when_no_abstract():
    from econlab.literature import BibEntry, verify_attribution

    tex = r"\section{理论} 某观点认为合作研发促进创新\cite{x2020}。\begin{thebibliography}{99}\end{thebibliography}"
    entry = BibEntry(key="x2020", title="Some paper", authors=["X"], year="2020")
    report = verify_attribution(tex, [entry], client=FakeClient({}),
                                llm=lambda p: '{"verdict":"supported","reason":"x"}', auto_llm=False)
    assert report.summary["undetermined"] == 1
    assert "无法判定" in report.results[0]["reason"]


def test_rate_limited_status_is_reported_not_mislabeled():
    """限流导致的无摘要必须提示重试，不能伪装成「文献无摘要」。"""
    from econlab.literature.attribution import judge_claim

    r = judge_claim("观点", "标题", "", llm=lambda p: "{}", abstract_status="rate_limited")
    assert r["verdict"] == "undetermined"
    assert "限流" in r["reason"]
    assert "重试" in r["reason"]


def test_verify_attribution_missing_key_is_undetermined():
    from econlab.literature import verify_attribution

    tex = r"\section{理论} 某观点\cite{ghost2020}。\begin{thebibliography}{99}\end{thebibliography}"
    report = verify_attribution(tex, [], client=FakeClient({}), llm=None, auto_llm=False)
    assert report.summary["undetermined"] == 1
    assert "不在 bibliography" in report.results[0]["reason"]


def test_write_attribution_report(tmp_path):
    from econlab.literature import BibEntry, verify_attribution, write_attribution_report

    tex = r"\section{理论} 观点\cite{x2020}。\begin{thebibliography}{99}\end{thebibliography}"
    entry = BibEntry(key="x2020", title="Some paper", authors=["X"], year="2020")
    report = verify_attribution(tex, [entry], client=FakeClient({}), llm=None, auto_llm=False)
    out = write_attribution_report(report, tmp_path / "attr.json")
    assert out.exists()
    assert "\"total\": 1" in out.read_text(encoding="utf-8")
