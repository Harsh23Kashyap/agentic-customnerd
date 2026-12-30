"""Render an agent run result as a shareable Markdown report.

Standard library only. Input is the build_result_object shape from
agent/orchestrator.py: {"end_output", "citations_obj", "confidence",
"agent_domain", "agent_mode", "retrieval_source_counts",
"agent_trace", "llm_calls"}. Unknown/missing fields are omitted,
never fatal, so older saved results still export.
"""

from __future__ import annotations

from typing import Any, List

_SKIP = {"", "not found", "not detected", "none", "null"}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in _SKIP else text


def _citations(result: dict) -> List[dict]:
    raw = result.get("citations_obj") or []
    if not isinstance(raw, list):
        return []
    return [c for c in raw if isinstance(c, dict) and _clean(c.get("title"))]


def _ref_line(index: int, cite: dict) -> str:
    authors = cite.get("authors") or cite.get("author_name") or cite.get("author")
    if isinstance(authors, list):
        authors = ", ".join(_clean(a) for a in authors if _clean(a))
    parts = [_clean(authors), _clean(cite.get("title"))]
    tail = " ".join(
        p for p in (_clean(cite.get("journal")), _clean(cite.get("date"))) if p
    )
    if tail:
        parts.append(tail)
    line = ". ".join(p for p in parts if p)
    doi = _clean(cite.get("doi"))
    url = _clean(cite.get("url"))
    if doi:
        link = doi if doi.startswith("http") else f"https://doi.org/{doi}"
        line += f" [{link}]({link})"
    elif url:
        line += f" [{url}]({url})"
    return f"{index}. {line}"


def run_result_to_markdown(question: str, result: Any) -> str:
    if not isinstance(result, dict):
        result = {}
    title = _clean(question) or "Untitled question"
    blocks = [f"# {title}"]

    meta = []
    if _clean(result.get("confidence")):
        meta.append(f"Confidence: {_clean(result['confidence'])}")
    if _clean(result.get("agent_domain")):
        meta.append(f"Domain: {_clean(result['agent_domain'])}")
    if _clean(result.get("agent_mode")):
        meta.append(f"Mode: {_clean(result['agent_mode'])}")
    counts = result.get("retrieval_source_counts")
    if isinstance(counts, dict) and counts:
        meta.append(
            "Sources: "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )
    if meta:
        blocks.append(" · ".join(meta))

    answer = _clean(result.get("end_output") or result.get("final_output"))
    if answer:
        blocks.append(answer)

    cites = _citations(result)
    if cites:
        blocks.append("## References")
        blocks.append("\n".join(_ref_line(i, c) for i, c in enumerate(cites, 1)))

    trace = result.get("agent_trace")
    if isinstance(trace, list) and trace:
        lines = []
        for entry in trace:
            if isinstance(entry, dict) and _clean(entry.get("step")):
                detail = _clean(entry.get("detail"))
                lines.append(
                    f"- {_clean(entry['step'])}" + (f": {detail}" if detail else "")
                )
            elif _clean(entry):
                lines.append(f"- {_clean(entry)}")
        if lines:
            blocks.append("## Agent trace")
            blocks.append("\n".join(lines))

    llm = result.get("llm_calls")
    if isinstance(llm, dict) and llm:
        bits = [f"{k}={v}" for k, v in sorted(llm.items()) if v is not None]
        if bits:
            blocks.append("---\n\n_LLM usage: " + ", ".join(bits) + "_")
    return "\n\n".join(blocks) + "\n"
