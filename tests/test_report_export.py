import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.report_export import run_result_to_markdown  # noqa: E402

RESULT = {
    "end_output": "Use a connection pool [1].",
    "citations_obj": [
        {
            "title": "Pooling guide",
            "author_name": "Ada",
            "url": "https://example.com/pool",
            "date": "2025",
        },
        "Not Found",
    ],
    "confidence": "high",
    "agent_domain": "CloudNerd",
    "agent_mode": "hybrid",
    "retrieval_source_counts": {"stackoverflow": 3},
    "agent_trace": [
        {"step": "search", "detail": "3 hits"},
        {"step": "synthesize"},
    ],
    "llm_calls": {"calls": 4, "total_tokens": 999},
}


def test_report_sections():
    md = run_result_to_markdown("How to pool?", RESULT)
    assert "# How to pool?" in md
    assert "Use a connection pool [1]." in md
    assert "Confidence: high" in md
    assert "CloudNerd" in md and "hybrid" in md
    assert "1. Ada" in md and "Pooling guide" in md
    assert "https://example.com/pool" in md
    assert "Not Found" not in md
    assert "- search: 3 hits" in md
    assert "- synthesize" in md


def test_report_tolerates_empty_result():
    md = run_result_to_markdown("", {})
    assert "Untitled question" in md
    assert "## References" not in md
    assert "## Agent trace" not in md


def test_endpoint_wiring_in_main():
    main = os.path.join(os.path.dirname(__file__), "..", "main.py")
    if not os.path.exists(main):
        return
    src = open(main, encoding="utf-8").read()
    assert "/agent/export_report" in src
    assert "report_export" in src
