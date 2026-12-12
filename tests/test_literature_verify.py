"""文献核验器单元测试：全部 mock，不依赖网络。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from econlab.literature import (  # noqa: E402
    BibEntry,
    parse_bibliography,
    verify_bibliography,
)
from econlab.literature.verify import (  # noqa: E402
    _title_similarity,
    write_report,
)


SAMPLE_BIB = r"""
\begin{thebibliography}{99}
\bibitem{cohen1990} Cohen, W. M., and Levinthal, D. A. (1990).
Absorptive capacity: A new perspective on learning and innovation.
\emph{Administrative Science Quarterly}, 35(1), 128--152.

\bibitem{imbens2015} Imbens, G. W., and Rubin, D. B. (2015).
\emph{Causal Inference for Statistics, Social, and Biomedical Sciences}. Cambridge University Press.

\bibitem{wang2023} 王靖宇, 刘长翠, 张宏亮 (2023).
产学研合作与企业创新质量——内部吸收能力与外部行业特征的调节作用. \emph{管理评论}, 35(2), 147--155.
\end{thebibliography}
"""


class FakeClient:
    """按 URL 返回预设结果，可注入异常。"""

    def __init__(self, mapping: dict[str, dict], fail: bool = False):
        self.mapping = mapping
        self.fail = fail
        self.calls: list[str] = []

    def get_json(self, url, headers, timeout):
        self.calls.append(url)
        if self.fail:
            raise RuntimeError("429 Too Many Requests")
        for key, value in self.mapping.items():
            if key in url:
                return value
        return {"results": [], "message": {"items": []}}


def test_parse_bibliography_fields():
    entries = parse_bibliography(SAMPLE_BIB)
    assert len(entries) == 3

    cohen = entries[0]
    assert cohen.key == "cohen1990"
    assert cohen.year == "1990"
    assert cohen.first_author_surname == "Cohen"
    assert "Absorptive capacity" in cohen.title
    assert cohen.journal == "Administrative Science Quarterly"
    assert (cohen.volume, cohen.issue, cohen.pages) == ("35", "1", "128–152")

    book = entries[1]
    assert "Causal Inference" in book.title      # 书名提升为标题
    assert book.journal == ""                    # 书名不再冒充期刊

    cn = entries[2]
    assert cn.first_author_surname == "王靖宇"
    assert "产学研合作" in cn.title
    assert cn.journal == "管理评论"


def test_title_similarity_handles_case_and_punct():
    assert _title_similarity("Robust Inference with Multiway Clustering", "robust inference with multiway clustering!") > 0.95
    assert _title_similarity(" absorptive capacity ", "ABSORPTIVE-CAPACITY") > 0.8
    assert _title_similarity("A note on instruments", "Conversion of GDP to PPP") < 0.3


def test_verify_verified_with_openalex():
    entry = parse_bibliography(SAMPLE_BIB)[0]
    work = {
        "display_name": "Absorptive capacity: A new perspective on learning and innovation",
        "publication_year": 1990,
        "authorships": [{"author": {"display_name": "Wesley M. Cohen"}}],
        "locations": [{"source": {"display_name": "Administrative Science Quarterly"}}],
        "biblio": {"volume": "35", "issue": "1", "first_page": "128", "last_page": "152"},
        "doi": "https://doi.org/10.2307/2393203",
    }
    client = FakeClient({"api.openalex.org": {"results": [work]}})
    report = verify_bibliography([entry], client=client, interval=0, use_crossref=False)

    assert report.summary["verified"] == 1
    r = report.results[0]
    assert r["status"] == "verified"
    assert r["checks"]["year"] == "ok"
    assert r["checks"]["author"] == "ok"
    assert r["checks"]["journal"] == "ok"
    assert r["doi"].endswith("2393203")
    assert not any("api.crossref.org" in c for c in client.calls)


def test_verify_falls_back_to_crossref_on_429():
    entry = parse_bibliography(SAMPLE_BIB)[0]
    item = {
        "DOI": "10.2307/2393203",
        "title": ["Absorptive capacity: A new perspective on learning and innovation"],
        "issued": {"date-parts": [[1990]]},
        "author": [{"given": "Wesley", "family": "Cohen"}],
        "container-title": ["Administrative Science Quarterly"],
        "volume": "35", "issue": "1", "page": "128-152",
    }

    class OpenAlexFailThenCrossref(FakeClient):
        def get_json(self, url, headers, timeout):
            self.calls.append(url)
            if "api.openalex.org" in url:
                raise RuntimeError("429 Too Many Requests")
            return {"message": {"items": [item]}}

    client = OpenAlexFailThenCrossref({})
    report = verify_bibliography([entry], client=client, interval=0, use_crossref=True)

    assert report.summary["verified"] == 1
    assert report.results[0]["source"] == "Crossref"
    assert any("api.openalex.org" in c for c in client.calls)
    assert any("api.crossref.org" in c for c in client.calls)


def test_verify_all_network_fail_is_unverified_not_crash():
    entry = parse_bibliography(SAMPLE_BIB)[0]
    client = FakeClient({}, fail=True)
    report = verify_bibliography([entry], client=client, interval=0, use_crossref=True)

    assert report.summary["unverified"] == 1
    assert report.results[0]["status"] == "unverified"
    assert "429" in report.results[0]["reason"]
    assert report.notes  # 降级记录不为空


def test_verify_not_found_on_low_similarity():
    entry = parse_bibliography(SAMPLE_BIB)[0]
    work = {
        "display_name": "An unrelated paper about national accounting",
        "publication_year": 1990,
        "authorships": [], "locations": [], "biblio": {},
    }
    client = FakeClient({"api.openalex.org": {"results": [work]}})
    report = verify_bibliography([entry], client=client, interval=0, use_crossref=False)

    assert report.summary["not_found"] == 1
    assert "相似度" in report.results[0]["reason"]
    assert "not_found" in report.results[0]["status"]


def test_verify_cache_hit_skips_network():
    entry = parse_bibliography(SAMPLE_BIB)[0]
    cache = {
        "cohen1990": {
            "status": "verified", "source": "OpenAlex",
            "reason": "", "doi": "cached", "checks": {},
        }
    }
    cache_file = Path("/tmp/econlab_ref_cache_test.json")
    cache_file.write_text(__import__("json").dumps(cache), encoding="utf-8")

    class NoNetwork(FakeClient):
        def get_json(self, url, headers, timeout):
            raise AssertionError("缓存命中时不应发起网络请求")

    report = verify_bibliography(
        [entry], client=NoNetwork({}), cache_path=cache_file, interval=0, use_crossref=False
    )
    assert report.results[0]["from_cache"] is True
    assert report.results[0]["status"] == "verified"
    cache_file.unlink(missing_ok=True)


def test_verify_suspect_on_title_close_but_meta_mismatch():
    entry = BibEntry(key="x", title="Absorptive capacity: a new perspective on learning", year="1990", authors=["Cohen"])
    work = {
        "display_name": "Absorptive capacity: a new perspective on learning",
        "publication_year": 2010,
        "authorships": [{"author": {"display_name": "Someone Else"}}],
        "locations": [], "biblio": {},
    }
    client = FakeClient({"api.openalex.org": {"results": [work]}})
    report = verify_bibliography([entry], client=client, interval=0, use_crossref=False)
    assert report.results[0]["status"] == "suspect"


def test_write_report(tmp_path):
    entry = parse_bibliography(SAMPLE_BIB)[0]
    report = verify_bibliography([entry], client=FakeClient({}, fail=True), interval=0, use_crossref=False)
    out = write_report(report, tmp_path / "sub" / "report.json")
    assert out.exists()
    assert "\"total\": 1" in out.read_text(encoding="utf-8")
