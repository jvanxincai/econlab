"""Uploaded datasets: content-addressed on disk, profiled by a subprocess.

The web process never imports pandas. A file lands in ``data/uploads`` under a
name derived from its SHA-256, so re-uploading the same file reuses the profile
instead of re-parsing it, and a run can cite its data by hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPLOADS = ROOT / "data" / "uploads"
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

ALLOWED = {".csv", ".tsv", ".tab", ".dta", ".xlsx", ".xls"}
MAX_BYTES = 200 * 1024 * 1024

# 与 scripts/inspect_data.py 的 TREAT_NAME_HINTS 保持一致：那个脚本跑在分析解释器里，
# 这里跑在 Web 解释器里，两边各自保留一份纯标准库的判定，避免跨环境 import 数据栈。
TREAT_NAME_HINTS = (
    "treat", "policy", "pilot", "reform", "shock", "experiment",
    "intervention", "did_", "政策", "试点", "处理组", "实验组", "干预", "改革", "冲击",
)


def _is_policy_treat(name: str) -> bool:
    low = str(name).strip().lower()
    return any(h in low for h in TREAT_NAME_HINTS)


def _sanitize_guess(meta: dict) -> dict:
    """把历史 meta 里"猜出来的政策设定"降级掉，不重跑一遍上传解析。

    旧版本会把任意单位内恒定的 0/1 属性列（soe、public…）猜成 DID 处理组，
    还会按年份中位数编一个政策实施年。上传数据是按内容哈希缓存的，只修
    inspect_data.py 对已经上传过的文件不生效，所以出口这里再兜一道。
    """
    guess = dict(meta.get("guess") or {})
    treat = guess.get("treat")
    if treat and not _is_policy_treat(treat):
        guess["treat"] = None
        # 旧画像把它从控制变量里剔出去当了处理组，降级后要还回去。
        controls = list(guess.get("controls") or [])
        if treat not in controls:
            controls.append(treat)
        guess["controls"] = controls
    if guess.get("shock_year") and guess.get("shock_year_source") != "inferred":
        guess["shock_year"] = None
    if not guess.get("treat"):
        guess["shock_year"] = None
    return guess


def _py() -> str:
    return str(ANALYSIS_PY) if ANALYSIS_PY.exists() else sys.executable


def _safe(name: str) -> str:
    stem = re.sub(r"[^0-9A-Za-z_.\u4e00-\u9fff-]+", "_", Path(name).stem)[:40] or "data"
    return stem


def save(name: str, blob: bytes) -> dict:
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise ValueError(f"不支持的文件类型 {suffix}，请上传 csv / tsv / dta / xlsx")
    if len(blob) > MAX_BYTES:
        raise ValueError("文件超过 200 MB")

    digest = hashlib.sha256(blob).hexdigest()
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{digest[:12]}__{_safe(name)}{suffix}"
    if not path.exists():
        path.write_bytes(blob)

    meta_path = UPLOADS / f"{digest[:12]}.meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("file") == path.name and meta.get("columns"):
            return _public(meta, digest)

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        [_py(), str(ROOT / "scripts/inspect_data.py"), "--path", str(path), "--out", str(meta_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=CREATE_NO_WINDOW,
        timeout=180,
    )
    if proc.returncode != 0 or not meta_path.exists():
        raise ValueError(f"解析失败：{(proc.stdout or '')[-300:]}{(proc.stderr or '')[-300:]}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["path"] = str(path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return _public(meta, digest)


def _public(meta: dict, digest: str) -> dict:
    return {
        "dataset_id": digest[:12],
        "sha256": digest,
        "file": meta.get("file"),
        "path": meta.get("path"),
        "n_rows": meta.get("n_rows"),
        "n_cols": meta.get("n_cols"),
        "columns": meta.get("columns", []),
        "guess": _sanitize_guess(meta),
        "preview": meta.get("preview", {}),
    }


def load(dataset_id: str) -> dict:
    meta_path = UPLOADS / f"{dataset_id}.meta.json"
    if not meta_path.exists():
        raise KeyError(dataset_id)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    blob = UPLOADS / meta["file"]
    digest = ""
    if blob.exists():
        digest = hashlib.sha256(blob.read_bytes()).hexdigest()
    if not meta.get("path"):
        meta["path"] = str(blob)
    return _public(meta, digest or dataset_id)


def list_all() -> list[dict]:
    if not UPLOADS.exists():
        return []
    out = []
    for meta_path in sorted(UPLOADS.glob("*.meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        out.append(
            {
                "dataset_id": meta_path.name.split(".")[0],
                "file": meta.get("file"),
                "n_rows": meta.get("n_rows"),
                "n_cols": meta.get("n_cols"),
            }
        )
    return out
