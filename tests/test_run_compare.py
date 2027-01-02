import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.run_compare import compare_run_results  # noqa: E402

BEFORE = {
    "end_output": "Use a pool.",
    "citations_obj": [
        {"title": "Pooling guide", "doi": "10.1/abc"},
        {"title": "Old note", "url": "https://example.com/old"},
    ],
    "confidence": "medium",
    "agent_domain": "CloudNerd",
    "retrieval_source_counts": {"stackoverflow": 3, "docs": 1},
    "agent_trace": [{"step": "search"}, {"step": "synthesize"}],
    "llm_calls": {"calls": 4, "total_tokens": 900},
}
AFTER = {
    "end_output": "Use a bounded pool with timeouts.",
    "citations_obj": [
        {"title": "Pooling guide", "doi": "https://doi.org/10.1/ABC"},
        {"title": "Timeouts", "url": "https://example.com/timeouts"},
    ],
    "confidence": "high",
    "agent_domain": "CloudNerd",
    "retrieval_source_counts": {"stackoverflow": 5},
    "agent_trace": [{"step": "search"}, {"step": "verify"}, {"step": "synthesize"}],
    "llm_calls": {"calls": 6, "total_tokens": 1200},
}


def test_answer_and_confidence_change():
    out = compare_run_results(BEFORE, AFTER)
    assert out["answer_changed"] is True
    assert out["confidence"] == {"before": "medium", "after": "high"}
    assert out["domain_changed"] is False


def test_citation_added_removed_kept():
    out = compare_run_results(BEFORE, AFTER)
    assert out["citations_kept"] == ["Pooling guide"]
    assert out["citations_added"] == ["Timeouts"]
    assert out["citations_removed"] == ["Old note"]


def test_source_and_llm_deltas():
    out = compare_run_results(BEFORE, AFTER)
    assert out["retrieval_source_delta"] == {"docs": -1, "stackoverflow": 2}
    assert out["llm_calls_delta"] == {"calls": 2, "total_tokens": 300}


def test_trace_steps():
    out = compare_run_results(BEFORE, AFTER)
    assert out["trace_steps_added"] == ["verify"]
    assert out["trace_steps_removed"] == []


def test_identical_and_empty():
    out = compare_run_results(BEFORE, BEFORE)
    assert out["answer_changed"] is False
    assert out["citations_added"] == [] and out["citations_removed"] == []
    out = compare_run_results(None, None)
    assert out["answer_changed"] is False


def test_endpoint_wiring_in_main():
    main = os.path.join(os.path.dirname(__file__), "..", "main.py")
    if not os.path.exists(main):
        return
    src = open(main, encoding="utf-8").read()
    assert "/agent/compare_runs" in src
    assert "run_compare" in src
