"""PDF 必须默认内联预览，只有显式下载才是附件。

回归的是这样一个真实故障：``FileResponse(..., filename=...)`` 会让 Starlette
默认加上 ``Content-Disposition: attachment``。于是浏览器把响应当下载处理——
点开「论文 PDF」标签看到的是一片空白，而且页面一打开就弹下载框。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from econlab import pipeline
from econlab.api import app as api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    paper_dir = runs / "20260101-000000" / "paper"
    paper_dir.mkdir(parents=True)
    (paper_dir / "main.pdf").write_bytes(b"%PDF-1.4\n% test\n")
    monkeypatch.setattr(pipeline, "RUNS", runs)
    return TestClient(api.app)


def test_preview_is_inline(client):
    r = client.get("/api/runs/20260101-000000/paper.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    # 关键：不能是 attachment，否则 iframe 里渲染不出来、还会触发下载
    assert r.headers["content-disposition"].startswith("inline")


def test_explicit_download_is_attachment(client):
    r = client.get("/api/runs/20260101-000000/paper.pdf?download=1")
    assert r.status_code == 200
    cd = r.headers["content-disposition"]
    assert cd.startswith("attachment")
    assert "econlab-20260101-000000.pdf" in cd


def test_missing_pdf_is_404(client):
    r = client.get("/api/runs/nope/paper.pdf")
    assert r.status_code == 404
