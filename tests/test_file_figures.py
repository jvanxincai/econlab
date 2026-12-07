"""/file 是网页上 PNG 的唯一入口：必须内联显示，且不能越出 run 目录。

回归点：一旦给 FileResponse 传了 filename，Starlette 会加 attachment，
页面上的 <img> 就会变成「一打开网页就下载」——test_pdf_response 已经踩过一次。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from econlab import pipeline
from econlab.api import app as api

RUN_ID = "20260101-000000"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    d = runs / RUN_ID
    (d / "paper" / "figures").mkdir(parents=True)
    (d / "paper" / "figures" / "F1.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake")
    (d / "secret.txt").write_text("inside", encoding="utf-8")
    # 同前缀的兄弟目录：旧的 startswith 判断会把它误当成 run 内文件
    evil = runs / f"{RUN_ID}-evil"
    evil.mkdir(parents=True)
    (evil / "secret.txt").write_text("outside", encoding="utf-8")
    monkeypatch.setattr(pipeline, "RUNS", runs)
    return TestClient(api.app)


def test_png_is_inline_with_correct_mime(client):
    r = client.get(f"/api/runs/{RUN_ID}/file", params={"path": "paper/figures/F1.png"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/png")
    assert "attachment" not in r.headers.get("content-disposition", "")


def test_traversal_is_blocked(client):
    for path in (
        "../../secret.txt",
        f"../{RUN_ID}-evil/secret.txt",
        "paper/figures/../../../secret.txt",
        "%2e%2e%2fsecret.txt",
    ):
        r = client.get(f"/api/runs/{RUN_ID}/file", params={"path": path})
        assert r.status_code == 404, path


def test_missing_file_and_directory_are_404(client):
    assert client.get(f"/api/runs/{RUN_ID}/file", params={"path": "nope.png"}).status_code == 404
    assert client.get(f"/api/runs/{RUN_ID}/file", params={"path": "paper/figures"}).status_code == 404
