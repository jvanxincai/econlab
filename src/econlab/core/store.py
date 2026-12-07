"""Content-addressed run store.

Layout::

    runs/<run_id>/
        events.jsonl          append-only journal (source of truth)
        state.json            folded snapshot (rebuildable)
        artifacts/<kind>/<key>.<ext>
        scripts/<table_id>/<n>.py
        results/<table_id>.json
        tables/<table_id>.tex + .values.json
        figures/, paper/, logs/
        lock.json
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..settings import SCHEMA_VERSION, runs_root
from .events import utcnow
from .journal import Journal


@dataclass(frozen=True)
class ArtifactRef:
    key: str
    kind: str
    path: str
    sha256: str
    bytes: int
    stage: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_run_id(run_id: str | None = None) -> str:
    if run_id:
        return run_id
    return "r_" + utcnow().replace("-", "").replace(":", "").replace(".", "")[:15].replace("T", "_")


class RunStore:
    """Filesystem layout + atomic writes + content addressing for one run."""

    def __init__(self, run_id: str | None = None, root: Path | None = None) -> None:
        self.run_id = ensure_run_id(run_id)
        self.root = Path(root) if root else runs_root()
        self.run_dir = self.root / self.run_id
        self.journal = Journal(self.run_dir / "events.jsonl")

    # ------------------------------------------------------------------ paths
    @property
    def state_path(self) -> Path:
        return self.run_dir / "state.json"

    @property
    def artifacts_dir(self) -> Path:
        return self.run_dir / "artifacts"

    @property
    def scripts_dir(self) -> Path:
        return self.run_dir / "scripts"

    @property
    def results_dir(self) -> Path:
        return self.run_dir / "results"

    @property
    def tables_dir(self) -> Path:
        return self.run_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.run_dir / "figures"

    @property
    def paper_dir(self) -> Path:
        return self.run_dir / "paper"

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"

    def ensure(self) -> "RunStore":
        for d in (
            self.artifacts_dir,
            self.scripts_dir,
            self.results_dir,
            self.tables_dir,
            self.figures_dir,
            self.paper_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        return self

    # ------------------------------------------------------------------ io
    @staticmethod
    def atomic_write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    @staticmethod
    def atomic_write_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def write_json(self, path: Path, obj: Any) -> None:
        self.atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))

    def read_json(self, path: Path, default: Any = None) -> Any:
        if not Path(path).exists():
            return default
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------ artifacts
    @staticmethod
    def artifact_key(kind: str, *parts: Any) -> str:
        h = hashlib.sha256()
        h.update(str(kind).encode("utf-8"))
        for part in parts:
            h.update(b"\x1f")
            if isinstance(part, (bytes, bytearray)):
                h.update(bytes(part))
            else:
                h.update(str(part).encode("utf-8"))
        return h.hexdigest()

    def put_artifact(
        self,
        kind: str,
        data: str | bytes,
        *,
        key_parts: tuple[Any, ...] = (),
        ext: str = ".json",
        stage: str = "",
        name: str | None = None,
    ) -> ArtifactRef:
        payload = data.encode("utf-8") if isinstance(data, str) else data
        key = self.artifact_key(kind, *key_parts, hashlib.sha256(payload).hexdigest())
        target = self.artifacts_dir / kind / (name or key[:16] + ext)
        if not target.exists():
            self.atomic_write_bytes(target, payload)
        ref = ArtifactRef(
            key=key,
            kind=kind,
            path=str(target),
            sha256=hashlib.sha256(payload).hexdigest(),
            bytes=len(payload),
            stage=stage,
            created_at=utcnow(),
        )
        self.journal.append(
            "artifact.created",
            {"key": key, "kind": kind, "path": str(target), "sha256": ref.sha256, "bytes": ref.bytes, "stage": stage},
        )
        return ref

    # ------------------------------------------------------------------ state
    def rebuild_state(self):
        from .state import fold  # local import keeps module graph acyclic

        state = fold(self.journal.read_all())
        self.atomic_write_text(self.state_path, state.to_json())
        return state

    def load_state(self):
        from .state import RunState

        if self.state_path.exists():
            with open(self.state_path, "r", encoding="utf-8") as fh:
                return _state_from_dict(json.load(fh))
        if self.journal.path.exists() and self.journal.path.stat().st_size > 0:
            return self.rebuild_state()
        return RunState(schema_version=SCHEMA_VERSION, run_id=self.run_id)

    def save_state(self, state) -> None:
        self.atomic_write_text(self.state_path, state.to_json())


def _state_from_dict(d: dict):
    from .state import RunState

    allowed = set(RunState.__dataclass_fields__)  # type: ignore[attr-defined]
    return RunState(**{k: v for k, v in d.items() if k in allowed})
