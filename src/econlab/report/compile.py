"""LaTeX compilation with structured error extraction."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

ERROR_PATTERNS = [
    re.compile(r"^! (.+)$", re.M),
    re.compile(r"^(.+?):(\d+): (.+)$", re.M),
    re.compile(r"LaTeX Error: (.+)$", re.M),
    re.compile(r"Undefined control sequence", re.M),
    re.compile(r"Missing \\$ inserted", re.M),
]

WARNING_PATTERNS = {
    "undefined_reference": re.compile(r"LaTeX Warning: Reference `([^']+)' on page \d+ undefined"),
    "undefined_citation": re.compile(r"LaTeX Warning: Citation `([^']+)' on page \d+ undefined"),
    "font_shape": re.compile(r"Font shape `[^']+' undefined"),
}


@dataclass
class CompileResult:
    ok: bool
    exit_code: int
    errors: list[str] = field(default_factory=list)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    pages: int = 0
    pdf_path: str = ""
    log_tail: str = ""
    duration_ms: int = 0


def latex_available() -> bool:
    """xelatex 是必需项；latexmk 只是可选加速器。

    部分 Windows 上的 MiKTeX 装了 latexmk 但缺 perl 脚本引擎，
    latexmk 会直接无法启动（且不吐任何有意义的错误）。因此
    「latexmk 缺失或不可用」都不该阻断编译——xelatex 直跑两遍
    就能得到同样的 PDF。
    """
    return shutil.which("xelatex") is not None


def _xelatex_passes(paper_dir: Path, main: str, timeout_s: int) -> tuple[int, str]:
    """直接用 xelatex 跑两遍（第二遍解析交叉引用与目录）。"""
    last_code = -1
    last_out = ""
    for _ in range(2):
        proc = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error",
             "-file-line-error", main],
            cwd=str(paper_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=CREATE_NO_WINDOW,
        )
        last_code = proc.returncode
        last_out = proc.stdout or ""
        if last_code != 0:
            break
    return last_code, last_out


def _latexmk(paper_dir: Path, main: str, timeout_s: int) -> tuple[int, str] | None:
    """跑 latexmk；不可用或启动失败时返回 None，交由调用方回退。"""
    if shutil.which("latexmk") is None:
        return None
    try:
        proc = subprocess.run(
            ["latexmk", "-xelatex", "-interaction=nonstopmode",
             "-halt-on-error", "-file-line-error", main],
            cwd=str(paper_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=CREATE_NO_WINDOW,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        # latexmk 启动失败（如缺 perl）时 stdout/stderr 常为空，用 stderr 兜底
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, proc.stdout or ""


def compile_paper(paper_dir: str | Path, main: str = "main.tex", timeout_s: int = 180) -> CompileResult:
    paper_dir = Path(paper_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)
    if not (paper_dir / main).exists():
        return CompileResult(ok=False, exit_code=-1, errors=[f"{main} not found in {paper_dir}"])
    if not latex_available():
        return CompileResult(ok=False, exit_code=-1, errors=["xelatex not on PATH"])

    import time

    started = time.monotonic()
    ran = _latexmk(paper_dir, main, timeout_s)
    if ran is not None:
        exit_code, stdout = ran
    else:
        exit_code, stdout = -1, ""
    # latexmk 没产出 PDF（缺 perl、脚本引擎异常等）→ 回退 xelatex 直跑
    pdf_path = paper_dir / Path(main).with_suffix(".pdf")
    if not pdf_path.exists() or exit_code != 0:
        try:
            fb_code, fb_out = _xelatex_passes(paper_dir, main, timeout_s)
        except subprocess.TimeoutExpired:
            return CompileResult(
                ok=False,
                exit_code=-2,
                errors=[f"xelatex timed out after {timeout_s}s"],
                log_tail=(stdout or "")[-2000:],
            )
        if fb_code == 0 and pdf_path.exists():
            exit_code, stdout = fb_code, fb_out

    log_path = paper_dir / Path(main).with_suffix(".log")
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else stdout

    errors: list[str] = []
    for pattern in ERROR_PATTERNS:
        for hit in pattern.findall(log_text):
            msg = hit if isinstance(hit, str) else " > ".join(map(str, hit))
            msg = msg.strip()
            if msg and msg not in errors:
                errors.append(msg)

    warnings: dict[str, list[str]] = {}
    for name, pattern in WARNING_PATTERNS.items():
        found = pattern.findall(log_text)
        if found:
            warnings[name] = sorted({f if isinstance(f, str) else f[0] for f in found})[:20]

    pages = 0
    m = re.search(r"Output written on .*?\((\d+) pages?", log_text)
    if m:
        pages = int(m.group(1))
    pdf_path = paper_dir / Path(main).with_suffix(".pdf")
    ok = exit_code == 0 and pdf_path.exists() and not errors

    return CompileResult(
        ok=ok,
        exit_code=exit_code,
        errors=errors[:20],
        warnings=warnings,
        pages=pages,
        pdf_path=str(pdf_path) if pdf_path.exists() else "",
        log_tail="\n".join(log_text.splitlines()[-40:]),
        duration_ms=int((time.monotonic() - started) * 1000),
    )
