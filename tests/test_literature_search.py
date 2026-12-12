"""文献检索模块 + 检索→核验流水线测试：全部 mock，不依赖网络。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from econlab.literature import (  # noqa: E402
    SearchHit,
    hits_to_bibliography,
    search_topics,
    topics_from_run,
    verify_bibliography,
)
from econlab.literature.search import _hit_from_openalex, _latin_or_cjk_key  # noqa: E402


def _oa_work(title, year, first_author, cited=10, doi=""):
    return {
        "display_name": title,
        "publication_year": year,
        "authorships": [{"author": {"display_name": first_author}}],
        "locations": [{"source": {"display_name": "Administrative Science Quarterly"}}],
        "biblio": {"volume": "35", "issue": "1", "first_page": "128", "last_page": "152"},
        "doi": doi,
        "cited_by_count": cited,
    }


class FakeClient:
    """按查询串返回预设结果，可注入异常。

    by_query 的 key 可以是检索主题，也可以是文献标题——核验器按标题检索，
    检索器按主题检索，两者都会用到同一个 mock。
    """

    def __init__(self, by_query: dict[str, list[dict]], fail: bool = False):
        self.by_query = by_query
        self.fail = fail
        self.calls: list[str] = []

    def get_json(self, url, headers, timeout):
        from urllib.parse import parse_qs, urlparse
        self.calls.append(url)
        if self.fail:
            raise RuntimeError("429")
        q = parse_qs(urlparse(url).query)
        query = (q.get("search") or q.get("query.bibliographic") or [""])[0]
        results = self.by_query.get(query, [])
        if "api.crossref.org" in url:
            return {"message": {"items": []}}
        return {"results": results}


def test_openalex_hit_to_bibentry_and_key():
    h = _hit_from_openalex(
        _oa_work("Absorptive capacity: A new perspective", 1990, "Wesley Cohen", 5000),
        "absorptive capacity",
    )
    assert h.source == "OpenAlex"
    assert h.cited_by == 5000
    assert h.entry.year == "1990"
    assert h.entry.journal == "Administrative Science Quarterly"
    assert h.generated_key == "cohen_1990_absorptive"
    assert h.entry.key == h.generated_key


def test_key_generation_latin_and_cjk():
    assert _latin_or_cjk_key(["Wesley Cohen"], "1990", "Absorptive capacity") == "cohen_1990_absorptive"
    assert _latin_or_cjk_key(["Cohen, W."], "1990", "Absorptive") == "cohen_1990_absorptive"
    assert _latin_or_cjk_key(["王靖宇"], "2023", "产学研合作") == "王靖宇_2023"


def test_search_topics_calls_api_and_dedupes():
    work = _oa_work("Robust inference with multiway clustering", 2011, "A. Cameron", doi="10.1/x")
    client = FakeClient({"clustering": [work, work]})  # 同 DOI 重复
    hits = search_topics(["clustering"], client=client, use_crossref=False, interval=0)
    assert len(hits) == 1
    assert hits[0].entry.title.startswith("Robust inference")
    assert any("api.openalex.org" in c for c in client.calls)


def test_search_topics_dedupe_across_topics():
    work = _oa_work("Robust inference with multiway clustering", 2011, "A. Cameron", doi="10.1/x")
    client = FakeClient({"clustering": [work], "multiway": [work]})
    hits = search_topics(["clustering", "multiway"], client=client, use_crossref=False, interval=0)
    assert len(hits) == 1  # 跨主题同一文献去重


def test_search_topics_cache_hit_skips_network():
    work = _oa_work("Robust inference with multiway clustering", 2011, "A. Cameron")
    from econlab.literature.search import CACHE_VERSION
    cache = {"_version": CACHE_VERSION,
             "topics": {"clustering": [_hit_from_openalex(work, "clustering").to_dict()]}}
    cache_file = Path("/tmp/econlab_search_cache_test.json")
    cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    class NoNet(FakeClient):
        def get_json(self, url, headers, timeout):
            raise AssertionError("缓存命中不应发网络请求")

    hits = search_topics(["clustering"], client=NoNet({}), cache_path=cache_file,
                         use_crossref=False, interval=0)
    assert len(hits) == 1
    cache_file.unlink(missing_ok=True)


def test_search_filters_nonjournal_entries():
    """按 OpenAlex type 排除数据集/预印本，但不误删 locations 为空的正常期刊论文。"""
    journal = _oa_work("Robust inference with multiway clustering", 2011, "A. Cameron")
    journal["type"] = "article"
    journal["locations"] = []  # locations 为空但 type=article → 应保留
    dataset = _oa_work("Dataset for robust inference", 2018, "M. Lin")
    dataset["type"] = "dataset"
    preprint = _oa_work("A preprint on clustering", 2020, "J. Doe")
    preprint["type"] = "preprint"
    no_year = _oa_work("Some figure with no date", "None", "X. Yang")  # OpenAlex 缺年份时为 "None"
    no_year["type"] = "article"
    client = FakeClient({"clustering": [journal, dataset, preprint, no_year]})
    hits = search_topics(["clustering"], client=client, use_crossref=False, interval=0)
    assert len(hits) == 1
    assert hits[0].entry.title.startswith("Robust inference")


def test_search_decodes_html_entities():
    work = _oa_work("A &amp; B: Study", 2020, "J. Doe")
    work["locations"] = [{"source": {"display_name": "Journal of Business &amp; Econ"}}]
    h = _hit_from_openalex(work, "test")
    assert "&amp;" not in h.entry.journal
    assert "&amp;" not in h.entry.title
    assert "Journal of Business & Econ" == h.entry.journal


def test_search_all_network_fail_is_empty_not_crash():
    client = FakeClient({}, fail=True)
    hits = search_topics(["clustering"], client=client, use_crossref=True, interval=0)
    assert hits == []


def test_hits_to_bibliography_format():
    h = _hit_from_openalex(
        _oa_work("Absorptive capacity: A new perspective", 1990, "W. Cohen"),
        "absorptive capacity",
    )
    tex = hits_to_bibliography([h])
    assert r"\begin{thebibliography}" in tex
    assert r"\bibitem{cohen_1990_absorptive}" in tex
    assert r"\emph{Administrative Science Quarterly}, 35(1), 128–152." in tex
    assert r"\end{thebibliography}" in tex


def test_search_then_verify_pipeline():
    """核心链路：检索命中 → BibEntry → 核验器 → 只有 verified 进候选。"""
    work = _oa_work(
        "Absorptive capacity: A new perspective on learning and innovation",
        1990, "Wesley Cohen", doi="10.2307/2393203",
    )
    client = FakeClient({"absorptive capacity": [work]})

    hits = search_topics(["absorptive capacity"], client=client, use_crossref=False, interval=0)
    # 核验器按标题检索；同一个 mock 也要能按标题返回该文献。
    client.by_query[work["display_name"]] = [work]
    report = verify_bibliography([h.entry for h in hits], client=client,
                                 use_crossref=False, interval=0)
    status = {r["key"]: r["status"] for r in report.results}

    verified = [h for h in hits if status.get(h.entry.key) == "verified"]
    assert len(verified) == 1
    assert verified[0].entry.first_author_surname == "Wesley Cohen"
    assert r"\bibitem{cohen_1990_absorptive" in hits_to_bibliography(verified)


def test_topics_from_run_extraction(tmp_path):
    (tmp_path / "study.json").write_text(
        json.dumps({"keywords": "合作研发；创新质量"}), encoding="utf-8"
    )
    (tmp_path / "design.json").write_text(
        json.dumps({"key": ["合作研发"], "outcome": "创新质量", "mediators": ["吸收能力"]}),
        encoding="utf-8",
    )
    topics = topics_from_run(tmp_path)
    assert "合作研发" in topics
    assert "创新质量" in topics
    assert "合作研发 创新质量" in topics
    assert any("吸收能力" in t for t in topics)
