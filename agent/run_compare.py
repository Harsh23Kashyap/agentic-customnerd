"""Compare two agent run results (build_result_object shape).

Standard library only. Re-running a question (another domain, a retry,
a prompt change) previously left the caller eyeballing two SSE payloads
to see what actually changed. This diffs the parts that matter: the
answer, which citations were kept/added/removed (matched by DOI, then
URL, then title, so a re-formatted DOI still counts as kept),
confidence/domain/mode, retrieval source counts, trace steps and LLM
usage. Unknown or missing fields are treated as empty, never fatal.
"""

from __future__ import annotations

import re
from typing import Any

_SKIP = {"", "not found", "not detected", "none", "null"}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in _SKIP else text


def _result(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _answer(result: dict) -> str:
    return _clean(result.get("end_output") or result.get("final_output"))


def _identity(cite: dict) -> str:
    doi = _clean(cite.get("doi")).lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        doi = doi.removeprefix(prefix)
    if doi.strip():
        return "doi:" + doi.strip()
    url = _clean(cite.get("url")).lower().rstrip("/")
    if url:
        return "url:" + url
    return "title:" + re.sub(
        r"[^a-z0-9]+", " ", _clean(cite.get("title")).lower()
    ).strip()


def _citations(result: dict) -> dict[str, str]:
    raw = result.get("citations_obj") or []
    out: dict[str, str] = {}
    if isinstance(raw, list):
        for cite in raw:
            if isinstance(cite, dict) and _clean(cite.get("title")):
                out.setdefault(_identity(cite), _clean(cite.get("title")))
    return out


def _numeric_delta(before: Any, after: Any) -> dict:
    before = before if isinstance(before, dict) else {}
    after = after if isinstance(after, dict) else {}
    delta = {}
    for key in sorted(set(before) | set(after)):
        b, a = before.get(key), after.get(key)
        if isinstance(b, (int, float)) or isinstance(a, (int, float)):
            diff = (a or 0) - (b or 0)
            if diff:
                delta[key] = diff
    return delta


def _trace_steps(result: dict) -> list[str]:
    trace = result.get("agent_trace")
    steps = []
    if isinstance(trace, list):
        for entry in trace:
            if isinstance(entry, dict) and _clean(entry.get("step")):
                steps.append(_clean(entry["step"]))
            elif _clean(entry):
                steps.append(_clean(entry))
    return steps


def compare_run_results(before: Any, after: Any) -> dict:
    b, a = _result(before), _result(after)
    b_cites, a_cites = _citations(b), _citations(a)
    b_steps, a_steps = _trace_steps(b), _trace_steps(a)
    return {
        "answer_changed": _answer(b) != _answer(a),
        "answer_chars": {"before": len(_answer(b)), "after": len(_answer(a))},
        "confidence": {
            "before": _clean(b.get("confidence")) or None,
            "after": _clean(a.get("confidence")) or None,
        },
        "domain_changed": _clean(b.get("agent_domain"))
        != _clean(a.get("agent_domain")),
        "mode_changed": _clean(b.get("agent_mode")) != _clean(a.get("agent_mode")),
        "citations_kept": sorted(
            a_cites[k] for k in a_cites.keys() & b_cites.keys()
        ),
        "citations_added": sorted(
            a_cites[k] for k in a_cites.keys() - b_cites.keys()
        ),
        "citations_removed": sorted(
            b_cites[k] for k in b_cites.keys() - a_cites.keys()
        ),
        "retrieval_source_delta": _numeric_delta(
            b.get("retrieval_source_counts"), a.get("retrieval_source_counts")
        ),
        "llm_calls_delta": _numeric_delta(b.get("llm_calls"), a.get("llm_calls")),
        "trace_steps_added": [s for s in a_steps if s not in b_steps],
        "trace_steps_removed": [s for s in b_steps if s not in a_steps],
    }
