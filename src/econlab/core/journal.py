"""Append-only JSONL journal with CRC validation and tail repair."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterable

from .events import CorruptEvent, Event, EventType, utcnow

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


class Journal:
    """One JSONL file per run. Append-only; readers reconstruct state by folding."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()
        self._lock = _lock_for(self.path)
        self._seq: int | None = None

    # ---------------------------------------------------------------- writing
    def append(self, type: str | EventType, payload: dict | None = None) -> Event:
        with self._lock:
            seq = (self._seq if self._seq is not None else self.last_seq()) + 1
            event = Event(seq=seq, type=str(type), ts=utcnow(), payload=payload or {})
            line = event.to_line()
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            self._seq = seq
            return event

    # ---------------------------------------------------------------- reading
    def last_seq(self) -> int:
        seq = 0
        for event in self.iter_events():
            seq = event.seq
        self._seq = seq
        return seq

    def iter_events(self, repair: bool = False) -> Iterable[Event]:
        with open(self.path, "r", encoding="utf-8", errors="strict") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    yield Event.from_line(line)
                except CorruptEvent:
                    if repair:
                        return
                    raise

    def read_all(self) -> list[Event]:
        return list(self.iter_events())

    def tail_from(self, since_seq: int, limit: int = 2000) -> list[Event]:
        events = [e for e in self.iter_events(repair=True) if e.seq > since_seq]
        return events[-limit:]

    # ---------------------------------------------------------------- repair
    def repair(self) -> int:
        """Drop trailing corrupt lines. Returns how many lines were removed."""
        events: list[Event] = []
        dropped = 0
        with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    events.append(Event.from_line(line))
                except CorruptEvent:
                    dropped += 1
        if dropped:
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                for event in events:
                    fh.write(event.to_line())
            os.replace(tmp, self.path)
            self._seq = events[-1].seq if events else 0
        return dropped
