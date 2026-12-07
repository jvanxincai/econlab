"""Subprocess execution of generated analysis scripts.

Design notes that matter on Windows:

* Generated code is never ``exec()``-ed in-process. One script, one fresh
  interpreter, one fresh working directory.
* Windows has no SIGINT for console-less processes, so the timeout ladder is
  ``CTRL_BREAK_EVENT`` -> wait 5s -> ``taskkill /T /F`` (kills the whole tree,
  which is what actually stops a stuck BLAS/numba worker).
* Output is captured in full to a log file but only head/tail slices are handed
  back to the model, so a runaway print loop cannot blow the context window.
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0
CREATE_NEW_PROCESS_GROUP = 0x00000200 if IS_WINDOWS else 0
MAX_CAPTURE_BYTES = 8 * 1024 * 1024

_ENV_ALLOWLIST = {
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "COMSPEC",
    "PATHEXT",
}


@dataclass
class ScriptSpec:
    python_exe: str
    script_path: Path
    workdir: Path
    timeout_s: int = 600
    extra_env: dict[str, str] = field(default_factory=dict)
    extra_paths: list[Path] = field(default_factory=list)
    head_tail_bytes: int = 8192

    def command(self) -> list[str]:
        return [self.python_exe, "-u", "-X", "utf8", str(self.script_path)]


@dataclass
class ExecResult:
    exit_code: int | None
    stdout: str
    stderr: str
    exec_time_ms: int
    timed_out: bool = False
    workdir: str = ""
    log_path: str = ""

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def stdout_head_tail(self, limit: int = 8192) -> str:
        return _head_tail(self.stdout, limit)

    def stderr_head_tail(self, limit: int = 8192) -> str:
        return _head_tail(self.stderr, limit)


def _head_tail(text: str, limit: int) -> str:
    if len(text) <= limit * 2:
        return text
    return f"{text[:limit]}\n... [{len(text) - 2 * limit} chars truncated] ...\n{text[-limit:]}"


def build_env(spec: ScriptSpec) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOWLIST}
    paths = [str(p) for p in spec.extra_paths]
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(paths),
            "PYTHONHASHSEED": "0",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(Path(spec.workdir) / ".mpl"),
        }
    )
    env.update(spec.extra_env)
    return env


def _reader(stream, sink: list[str], q: "queue.Queue[str]", tag: str) -> None:
    try:
        for line in stream:
            if sum(len(s) for s in sink) < MAX_CAPTURE_BYTES:
                sink.append(line)
            q.put(f"{tag}{line}")
    except Exception:  # pragma: no cover - stream torn down on kill
        pass
    finally:
        q.put(f"{tag}\x00EOF")


def _terminate_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
        )
    else:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover
        pass


def run_script(spec: ScriptSpec, on_line=None) -> ExecResult:
    """Run one script and return captured output. Never raises on script failure."""
    workdir = Path(spec.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "console.log"
    started = time.monotonic()

    proc = subprocess.Popen(
        spec.command(),
        cwd=str(workdir),
        env=build_env(spec),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
    )

    out_buf: list[str] = []
    err_buf: list[str] = []
    q: queue.Queue[str] = queue.Queue()
    threads = [
        threading.Thread(target=_reader, args=(proc.stdout, out_buf, q, ""), daemon=True),
        threading.Thread(target=_reader, args=(proc.stderr, err_buf, q, ""), daemon=True),
    ]
    for t in threads:
        t.start()

    deadline = started + spec.timeout_s
    timed_out = False
    live: list[str] = []
    eofs = 0

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 and proc.poll() is None:
            timed_out = True
            _terminate_tree(proc)
            break
        try:
            chunk = q.get(timeout=min(0.1, max(0.01, remaining)))
        except queue.Empty:
            if proc.poll() is not None and eofs >= 2:
                break
            continue
        if chunk.endswith("\x00EOF"):
            eofs += 1
            if eofs >= 2:
                break
            continue
        live.append(chunk)
        if on_line is not None:
            on_line(chunk)

    for t in threads:
        t.join(timeout=1.0)

    # drain whatever is queued after the join
    while True:
        try:
            chunk = q.get_nowait()
        except queue.Empty:
            break
        if not chunk.endswith("\x00EOF"):
            live.append(chunk)

    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover
        _terminate_tree(proc)

    elapsed_ms = int((time.monotonic() - started) * 1000)
    result = ExecResult(
        exit_code=proc.returncode,
        stdout="".join(out_buf),
        stderr="".join(err_buf),
        exec_time_ms=elapsed_ms,
        timed_out=timed_out,
        workdir=str(workdir),
        log_path=str(log_path),
    )
    Path(log_path).write_text(
        f"$ {' '.join(spec.command())}\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}\n",
        encoding="utf-8",
        errors="replace",
    )
    return result
