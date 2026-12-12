"""文献检索网页 API：路由只做校验与转发，业务层单独测试。

测试点：
1. 三个端点注册且能正确转发参数（search 在线程池执行，不能阻塞）；
2. 错误映射：找不到 run -> 404，空主题 -> 400；
3. 业务层 run_search 的编排：英译后检索、核验筛出 verified、可选观点核验。
所有网络调用都通过 monkeypatch 替换为假函数，测试不联网。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from econlab.api import literature_api
from econlab.api.app import app

client = TestClient(app)


def test_literature_routes_registered():
    paths = {r.path for r in app.routes}
    assert "/api/literature/status" in paths
    assert "/api/literature/topics" in paths
    assert "/api/literature/search" in paths


def test_status_endpoint():
    r = client.get("/api/literature/status")
    assert r.status_code == 200
    d = r.json()
    assert d["available"] is True
    assert "OpenAlex" in d["sources"]
    assert isinstance(d["term_map_size"], int)


def test_topics_endpoint_monkeypatched(monkeypatch):
    monkeypatch.setattr(
        literature_api, "topics_for_run",
        lambda run_id: {"run_id": run_id, "topics": ["合作研发"], "translated": ["collaborative R&D"]},
    )
    r = client.get("/api/literature/topics", params={"run_id": "fake"})
    assert r.status_code == 200
    assert r.json()["translated"] == ["collaborative R&D"]


def test_topics_endpoint_missing_run_is_404(monkeypatch):
    def _raise(run_id):
        raise FileNotFoundError("run nope not found")

    monkeypatch.setattr(literature_api, "topics_for_run", _raise)
    r = client.get("/api/literature/topics", params={"run_id": "nope"})
    assert r.status_code == 404


def test_search_endpoint_forwards_args(monkeypatch):
    captured = {}

    def _fake(**kwargs):
        captured.update(kwargs)
        return {"count": 0, "hits": [], "verification": {}, "bibtex": "", "verified_count": 0}

    monkeypatch.setattr(literature_api, "run_search", _fake)
    r = client.post("/api/literature/search", json={
        "topics": ["吸收能力"], "per_topic": 3, "translate": False,
        "verify": True, "use_crossref": False, "attribution": True,
    })
    assert r.status_code == 200
    assert captured["topics"] == ["吸收能力"]
    assert captured["per_topic"] == 3
    assert captured["translate"] is False
    assert captured["use_crossref"] is False
    assert captured["do_verify"] is True
    assert captured["do_attribution"] is True


def test_search_endpoint_empty_topics_is_400(monkeypatch):
    def _raise(**kwargs):
        raise ValueError("请至少输入一个检索主题")

    monkeypatch.setattr(literature_api, "run_search", _raise)
    r = client.post("/api/literature/search", json={"topics": []})
    assert r.status_code == 400
    assert "主题" in r.json()["detail"]


def test_search_endpoint_run_not_found_is_404(monkeypatch):
    def _raise(**kwargs):
        raise FileNotFoundError("run nope not found")

    monkeypatch.setattr(literature_api, "run_search", _raise)
    r = client.post("/api/literature/search", json={"topics": ["x"], "run_id": "nope"})
    assert r.status_code == 404


def test_run_search_orchestration(monkeypatch):
    """业务层：中文主题英译后检索；核验只保留 verified；生成 bibitem。"""
    seen = {}

    def fake_translate(topics):
        return ["collaborative R&D"]

    def fake_search(terms, **kwargs):
        seen["terms"] = terms
        # 两个 SearchHit：一个将核验通过，一个不通过
        from econlab.literature import BibEntry, SearchHit

        a = SearchHit(entry=BibEntry(key="k_ok", title="T1", year="2020",
                                     authors=["A"], journal="J"))
        b = SearchHit(entry=BibEntry(key="k_bad", title="T2", year="2021",
                                     authors=["B"], journal="K"))
        return [a, b]

    class FakeReport:
        results = [
            {"key": "k_ok", "status": "verified"},
            {"key": "k_bad", "status": "not_found"},
        ]

        def to_dict(self):
            return {"summary": {"verified": 1}, "results": self.results}

    def fake_verify(entries, **kwargs):
        seen["entry_keys"] = [e.key for e in entries]
        return FakeReport()

    def fake_bib(hits):
        seen["bib_keys"] = [h.entry.key for h in hits]
        return r"\bibitem{k_ok} ..."

    monkeypatch.setattr(literature_api.literature, "translate_topics", fake_translate)
    monkeypatch.setattr(literature_api.literature, "search_topics", fake_search)
    monkeypatch.setattr(literature_api.literature, "verify_bibliography", fake_verify)
    monkeypatch.setattr(literature_api.literature, "hits_to_bibliography", fake_bib)

    d = literature_api.run_search(topics=["合作研发"], translate=True, do_verify=True)
    assert seen["terms"] == ["collaborative R&D"]
    assert seen["entry_keys"] == ["k_ok", "k_bad"]
    assert seen["bib_keys"] == ["k_ok"]          # 只把核验通过的写成 bibitem
    assert d["verified_count"] == 1
    assert d["verified_keys"] == ["k_ok"]
    assert d["search_terms"] == ["collaborative R&D"]
    assert d["attribution"] is None             # 默认不做观点核验
    # 核验状态要合并进 hits，前端才能显示「已核验/未找到」
    statuses = {h["key"]: h.get("status") for h in d["hits"]}
    assert statuses == {"k_ok": "verified", "k_bad": "not_found"}
