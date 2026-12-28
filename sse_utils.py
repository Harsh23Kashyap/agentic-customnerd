"""SSE queue helpers — thread-safe queues for worker-thread agent + async SSE.

Also keeps a bounded in-memory record of each run (status, last progress update and
the final result) so a client that disconnects from the stream, connects late, or
polls instead of streaming can still fetch the finished answer by session id via
``GET /agent/result/{session_id}``. Records are process-local and expire: completed
runs are dropped after ``RUN_TTL_SECONDS`` and at most ``MAX_RETAINED_RUNS`` are
kept, oldest completed first. This is a convenience for eval scripts and reconnects,
not durable storage.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from typing import Any, Dict, Optional

update_queues: Dict[str, queue.Queue] = {}

MAX_RETAINED_RUNS = 100
RUN_TTL_SECONDS = 3600.0

_runs: Dict[str, Dict[str, Any]] = {}
_runs_lock = threading.Lock()


def _now() -> float:
    return time.time()


def _is_final(data: Any) -> bool:
    return isinstance(data, dict) and ("final_output" in data or "end_output" in data)


def _prune_locked() -> None:
    now = _now()
    expired = [sid for sid, run in _runs.items()
               if run["finished_at"] is not None
               and now - run["finished_at"] > RUN_TTL_SECONDS]
    for sid in expired:
        del _runs[sid]
    while len(_runs) > MAX_RETAINED_RUNS:
        # evict the oldest completed run; only touch a running one if none completed
        completed = [run for run in _runs.values() if run["finished_at"] is not None]
        pool = completed or list(_runs.values())
        oldest = min(pool, key=lambda run: run["started_at"])
        del _runs[oldest["session_id"]]


def register_run(session_id: str, query: Optional[str] = None) -> None:
    """Start tracking a run so its result can be fetched after the stream ends."""
    with _runs_lock:
        _runs[session_id] = {
            "session_id": session_id,
            "status": "running",
            "query": (query or "")[:500] or None,
            "started_at": _now(),
            "finished_at": None,
            "last_progress": None,
            "result": None,
        }
        _prune_locked()


def _record_update(session_id: str, data: Any) -> None:
    with _runs_lock:
        run = _runs.get(session_id)
        if run is None:
            if not _is_final(data):
                return  # progress for an untracked session: nothing to retain
            # error paths can send a final dict without registration; keep it fetchable
            run = {
                "session_id": session_id,
                "status": "running",
                "query": None,
                "started_at": _now(),
                "finished_at": None,
                "last_progress": None,
                "result": None,
            }
            _runs[session_id] = run
        if _is_final(data):
            run["status"] = "completed"
            run["result"] = data
            run["finished_at"] = _now()
        elif isinstance(data, str):
            run["last_progress"] = data
        _prune_locked()


def get_run(session_id: str) -> Optional[Dict[str, Any]]:
    """A copy of the run record, or None when unknown or expired."""
    with _runs_lock:
        _prune_locked()
        run = _runs.get(session_id)
        return dict(run) if run is not None else None


def clear_runs() -> None:
    with _runs_lock:
        _runs.clear()


def send_update_sync(session_id: str, data: Any) -> None:
    """Push an update from the agent worker thread (or async handler)."""
    _record_update(session_id, data)
    q = update_queues.get(session_id)
    if q is None:
        q = queue.Queue()
        update_queues[session_id] = q
    q.put(data)


async def send_update(session_id: str, data: Any) -> None:
    send_update_sync(session_id, data)


async def event_generator(session_id: str):
    q = update_queues.get(session_id)
    if q is None:
        q = queue.Queue()
        update_queues[session_id] = q
    try:
        while True:
            data = await asyncio.to_thread(q.get)
            if _is_final(data):
                yield {"event": "message", "data": json.dumps(data)}
                break
            yield {"event": "message", "data": json.dumps({"update": data})}
    finally:
        update_queues.pop(session_id, None)
