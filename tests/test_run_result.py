"""Run results survive the SSE stream: a client that disconnects, connects late or
polls instead of streaming can still fetch the finished answer by session id."""
import ast
import asyncio
from pathlib import Path

import pytest

import sse_utils


@pytest.fixture(autouse=True)
def clean_store():
    sse_utils.clear_runs()
    sse_utils.update_queues.clear()
    yield
    sse_utils.clear_runs()
    sse_utils.update_queues.clear()


def test_registered_run_reports_running_then_completed():
    sse_utils.register_run("s1", query="does X help?")
    run = sse_utils.get_run("s1")
    assert run["status"] == "running"
    assert run["query"] == "does X help?"
    assert run["result"] is None

    sse_utils.send_update_sync("s1", "searching...")
    assert sse_utils.get_run("s1")["last_progress"] == "searching..."

    sse_utils.send_update_sync("s1", {"end_output": "answer", "citations_obj": []})
    run = sse_utils.get_run("s1")
    assert run["status"] == "completed"
    assert run["result"]["end_output"] == "answer"
    assert run["finished_at"] >= run["started_at"]


def test_result_survives_sse_consumption():
    async def run():
        sse_utils.register_run("s2")
        sse_utils.send_update_sync("s2", {"final_output": "done"})
        async for _ in sse_utils.event_generator("s2"):
            pass
    asyncio.run(run())
    assert "s2" not in sse_utils.update_queues  # stream cleaned up as before
    assert sse_utils.get_run("s2")["result"]["final_output"] == "done"


def test_unknown_session_is_none():
    assert sse_utils.get_run("nope") is None


def test_unregistered_final_update_is_still_recorded():
    # error paths send a final dict without going through registration
    sse_utils.send_update_sync("s3", {"end_output": "busy"})
    assert sse_utils.get_run("s3")["status"] == "completed"


def test_completed_runs_expire(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(sse_utils, "_now", lambda: clock[0])
    sse_utils.register_run("old")
    sse_utils.send_update_sync("old", {"end_output": "x"})
    clock[0] += sse_utils.RUN_TTL_SECONDS + 1
    assert sse_utils.get_run("old") is None


def test_store_is_bounded_and_evicts_oldest_completed_first(monkeypatch):
    monkeypatch.setattr(sse_utils, "MAX_RETAINED_RUNS", 3)
    for i in range(3):
        sse_utils.register_run(f"s{i}")
        sse_utils.send_update_sync(f"s{i}", {"end_output": str(i)})
    sse_utils.register_run("new")
    assert sse_utils.get_run("s0") is None
    assert sse_utils.get_run("new")["status"] == "running"
    assert sse_utils.get_run("s2")["status"] == "completed"


def test_result_endpoint_returns_run_and_404s_unknown():
    from fastapi import HTTPException, Query

    tree = ast.parse((Path(__file__).parents[1] / "main.py").read_text())
    fn = next(n for n in tree.body
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "agent_result")
    fn.decorator_list = []
    namespace = dict(HTTPException=HTTPException, Query=Query, get_run=sse_utils.get_run,
                     asyncio=asyncio)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "main.py", "exec"), namespace)

    sse_utils.register_run("s9", query="q")
    out = asyncio.run(namespace["agent_result"]("s9", wait=0))
    assert out["session_id"] == "s9" and out["status"] == "running"

    with pytest.raises(HTTPException) as exc:
        asyncio.run(namespace["agent_result"]("missing", wait=0))
    assert exc.value.status_code == 404


def test_result_endpoint_wait_returns_when_run_finishes():
    from fastapi import HTTPException, Query
    import threading
    import time

    tree = ast.parse((Path(__file__).parents[1] / "main.py").read_text())
    fn = next(n for n in tree.body
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "agent_result")
    fn.decorator_list = []
    namespace = dict(HTTPException=HTTPException, Query=Query, get_run=sse_utils.get_run,
                     asyncio=asyncio)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "main.py", "exec"), namespace)

    sse_utils.register_run("s10")
    threading.Timer(0.2, lambda: sse_utils.send_update_sync(
        "s10", {"end_output": "late answer"})).start()
    started = time.monotonic()
    out = asyncio.run(namespace["agent_result"]("s10", wait=5))
    assert out["status"] == "completed"
    assert out["result"]["end_output"] == "late answer"
    assert time.monotonic() - started < 2
