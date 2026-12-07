"""Append-only event log primitives.

Every mutation of a run is an :class:`Event`. The log is the source of truth;
``state.json`` is a fold over it and can always be rebuilt. Each line carries a
CRC32 of its own body so a torn write at the tail can be detected and dropped
instead of silently corrupting the run.
"""

from __future__ import annotations

import datetime as _dt
import json
import zlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    RUN_CREATED = "run.created"
    RUN_STATUS = "run.status"
    STAGE_START = "stage.start"
    STAGE_END = "stage.end"
    GATE_RESULT = "gate.result"
    ARTIFACT = "artifact.created"
    TABLE_STATUS = "table.status"
    EXEC_START = "exec.start"
    EXEC_OUTPUT = "exec.output"
    EXEC_END = "exec.end"
    REPAIR_ROUND = "repair.round"
    LLM_RESPONSE = "llm.response"
    QUESTION = "question"
    SPEC_REQUEST = "spec.request"
    STATE_PATCH = "state.patch"
    PROTOCOL = "protocol.updated"
    ERROR = "error"


class CorruptEvent(ValueError):
    """Raised when a line fails its CRC check or cannot be parsed."""


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


@dataclass(slots=True)
class Event:
    seq: int
    type: str
    ts: str
    payload: dict[str, Any]

    def to_line(self) -> str:
        body: dict[str, Any] = {
            "seq": self.seq,
            "type": str(self.type),
            "ts": self.ts,
            "payload": self.payload,
        }
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str)
        body["crc"] = f"{zlib.crc32(raw.encode('utf-8')):08x}"
        return json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"

    @classmethod
    def from_line(cls, line: str) -> "Event":
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:  # torn tail write
            raise CorruptEvent(str(exc)) from exc
        if not isinstance(obj, dict) or "seq" not in obj:
            raise CorruptEvent("missing seq")
        expected = obj.pop("crc", None)
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
        if expected != f"{zlib.crc32(raw.encode('utf-8')):08x}":
            raise CorruptEvent(f"crc mismatch at seq={obj.get('seq')}")
        return cls(
            seq=int(obj["seq"]),
            type=str(obj["type"]),
            ts=str(obj["ts"]),
            payload=obj.get("payload") or {},
        )
