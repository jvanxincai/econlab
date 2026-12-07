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
    return shutil.which("latexmk") is not None and shutil.which("xelatex") is not None


def compile_paper(paper_dir: str | Path, main: str = "main.tex", timeout_s: int = 180) -> CompileResult:
    paper_dir = Path(paper_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)
    if not (paper_dir / main).exists():
        return CompileResult(ok=False, exit_code=-1, errors=[f"{main} not found in {paper_dir}"])
    if not latex_available():
        return CompileResult(ok=False, exit_code=-1, errors=["latexmk/xelatex not on PATH"])

    import time

    started = time.monotonic()
    cmd = [
        "latexmk",
        "-xelatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        main,
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(paper_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=CREATE_NO_WINDOW,
        )
        exit_code = proc.returncode
        stdout = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        return CompileResult(
            ok=False,
            exit_code=-2,
            errors=[f"latexmk timed out after {timeout_s}s"],
            log_tail=(exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
        )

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
