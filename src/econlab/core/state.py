"""Run state = fold over the event journal.

``RunState`` is a pure function of the event log. It is never mutated in place by
workers; only the single journal writer folds events and rewrites ``state.json``.
This is what makes crash recovery and SSE replay trivial.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .events import Event, EventType

STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")

STAGE_STATUS = ("pending", "running", "ok", "failed", "skipped")
TABLE_STATUS = ("queued", "running", "ok", "soft_ok", "infeasible", "failed", "waiting_user")


@dataclass
class RunState:
    schema_version: str = "1.0"
    run_id: str = ""
    topic: str = ""
    created_at: str = ""
    updated_at: str = ""
    last_event_seq: int = 0
    status: str = "idle"
    current_stage: str = "S0"
    stage_status: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, dict] = field(default_factory=dict)
    gate_results: list[dict] = field(default_factory=list)
    tables: dict[str, dict] = field(default_factory=dict)
    protocol_ref: dict | None = None
    freeze: dict | None = None
    budget: dict = field(
        default_factory=lambda: {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_cny": 0.0,
        }
    )
    counters: dict[str, int] = field(default_factory=dict)
    open_questions: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ misc
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "topic": self.topic,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_event_seq": self.last_event_seq,
            "status": self.status,
            "current_stage": self.current_stage,
            "stage_status": self.stage_status,
            "artifacts": self.artifacts,
            "gate_results": self.gate_results,
            "tables": self.tables,
            "protocol_ref": self.protocol_ref,
            "freeze": self.freeze,
            "budget": self.budget,
            "counters": self.counters,
            "open_questions": self.open_questions,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def hard_gate_failures(self) -> list[dict]:
        return [g for g in self.gate_results if g.get("severity") == "hard" and not g.get("ok")]

    def bump(self, counter: str, n: int = 1) -> None:
        self.counters[counter] = self.counters.get(counter, 0) + n


# --------------------------------------------------------------------- reducers
def _on_run_created(state: RunState, ev: Event) -> None:
    p = ev.payload
    state.run_id = p.get("run_id", state.run_id)
    state.topic = p.get("topic", state.topic)
    state.created_at = ev.ts
    state.status = "idle"
    state.current_stage = "S0"
    for stage in STAGES:
        state.stage_status.setdefault(stage, "pending")


def _on_run_status(state: RunState, ev: Event) -> None:
    state.status = ev.payload.get("status", state.status)


def _on_stage_start(state: RunState, ev: Event) -> None:
    stage = ev.payload["stage"]
    state.current_stage = stage
    state.stage_status[stage] = "running"
    state.bump("stage_starts")


def _on_stage_end(state: RunState, ev: Event) -> None:
    stage = ev.payload["stage"]
    state.stage_status[stage] = ev.payload.get("status", "ok")
    if ev.payload.get("artifact_key"):
        state.stage_status[stage] = ev.payload["status"]


def _on_gate(state: RunState, ev: Event) -> None:
    state.gate_results.append(ev.payload)
    if not ev.payload.get("ok") and ev.payload.get("severity") == "hard":
        state.bump("hard_gate_failures")


def _on_artifact(state: RunState, ev: Event) -> None:
    key = ev.payload["key"]
    state.artifacts[key] = {**ev.payload, "created_at": ev.ts}


def _on_table_status(state: RunState, ev: Event) -> None:
    tid = ev.payload["table_id"]
    current = state.tables.get(tid, {"table_id": tid, "status": "queued", "attempts": 0, "rounds": 0})
    current.update(ev.payload)
    current["updated_at"] = ev.ts
    state.tables[tid] = current


def _on_exec_end(state: RunState, ev: Event) -> None:
    state.bump("exec_runs")
    if ev.payload.get("timed_out"):
        state.bump("timeouts")


def _on_repair(state: RunState, ev: Event) -> None:
    state.bump("repairs")


def _on_llm(state: RunState, ev: Event) -> None:
    p = ev.payload
    state.budget["llm_calls"] = state.budget.get("llm_calls", 0) + 1
    state.budget["prompt_tokens"] = state.budget.get("prompt_tokens", 0) + int(p.get("prompt_tokens") or 0)
    state.budget["completion_tokens"] = state.budget.get("completion_tokens", 0) + int(
        p.get("completion_tokens") or 0
    )
    state.budget["cost_cny"] = round(state.budget.get("cost_cny", 0.0) + float(p.get("cost_cny") or 0), 6)


def _on_question(state: RunState, ev: Event) -> None:
    state.open_questions.append(ev.payload)
    state.status = "waiting_user"


def _on_protocol(state: RunState, ev: Event) -> None:
    state.protocol_ref = ev.payload.get("ref")
    if ev.payload.get("frozen"):
        state.freeze = {
            "protocol_hash": ev.payload.get("protocol_hash"),
            "frozen_at": ev.ts,
            "probe_ok": ev.payload.get("probe_ok", False),
        }


REDUCERS: dict[str, Callable[[RunState, Event], None]] = {
    EventType.RUN_CREATED: _on_run_created,
    EventType.RUN_STATUS: _on_run_status,
    EventType.STAGE_START: _on_stage_start,
    EventType.STAGE_END: _on_stage_end,
    EventType.GATE_RESULT: _on_gate,
    EventType.ARTIFACT: _on_artifact,
    EventType.TABLE_STATUS: _on_table_status,
    EventType.EXEC_END: _on_exec_end,
    EventType.REPAIR_ROUND: _on_repair,
    EventType.LLM_RESPONSE: _on_llm,
    EventType.QUESTION: _on_question,
    EventType.PROTOCOL: _on_protocol,
}


def fold(events: list[Event], state: RunState | None = None) -> RunState:
    """Apply events in seq order, producing a new state object."""
    st = state or RunState()
    for ev in events:
        reducer = REDUCERS.get(ev.type)
        if reducer is not None:
            reducer(st, ev)
        st.last_event_seq = max(st.last_event_seq, ev.seq)
        st.updated_at = ev.ts
    return st
