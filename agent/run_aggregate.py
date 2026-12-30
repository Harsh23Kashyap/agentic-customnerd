"""Aggregate many agent run results into one summary.

Standard library only. Comparing two runs shows what changed between
them; running a question set (an eval sweep, a domain switch, a retry
batch) needs the batch view instead: how many answers came back empty
or uncited, confidence/domain/mode mix, which sources the batch leaned
on, answer lengths, and total LLM/retrieval usage. Input is a list of
build_result_object payloads the caller already holds; stateless.
Unknown or missing fields are treated as empty, never fatal.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_SKIP = {"", "not found", "not detected", "none", "null"}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in _SKIP else text


def _identity(cite: dict) -> str:
    doi = _clean(cite.get("doi")).lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        doi = doi.removeprefix(prefix)
    if doi.strip():
        return "doi:" + doi.strip()
    url = _clean(cite.get("url")).lower().rstrip("/")
    if url:
        return "url:" + url
    return "title:" + re.sub(r"[^a-z0-9]+", " ", _clean(cite.get("title")).lower()).strip()


def _totals(results: list[dict], key: str) -> dict:
    out: Counter = Counter()
    for result in results:
        raw = result.get(key)
        if isinstance(raw, dict):
            for name, value in raw.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out[str(name)] += value
    return {k: (int(v) if float(v).is_integer() else v) for k, v in sorted(out.items())}


def aggregate_run_results(results: Any, *, top_cited: int = 10) -> dict:
    runs = [r for r in results if isinstance(r, dict)] if isinstance(results, list) else []
    answers = [_clean(r.get("end_output") or r.get("final_output")) for r in runs]
    cite_counts: Counter = Counter()
    cite_titles: dict[str, str] = {}
    total_citations = 0
    with_citations = 0
    for result in runs:
        raw = result.get("citations_obj")
        seen = set()
        if isinstance(raw, list):
            for cite in raw:
                if isinstance(cite, dict) and _clean(cite.get("title")):
                    total_citations += 1
                    ident = _identity(cite)
                    cite_titles.setdefault(ident, _clean(cite.get("title")))
                    if ident not in seen:
                        cite_counts[ident] += 1
                        seen.add(ident)
        if seen:
            with_citations += 1
    lengths = [len(a) for a in answers]
    return {
        "runs": len(runs),
        "empty_answers": sum(1 for a in answers if not a),
        "answers_with_citations": with_citations,
        "by_confidence": dict(Counter(_clean(r.get("confidence")).lower() or "unknown" for r in runs)),
        "by_domain": dict(Counter(_clean(r.get("agent_domain")) or "unknown" for r in runs)),
        "by_mode": dict(Counter(_clean(r.get("agent_mode")) or "unknown" for r in runs)),
        "total_citations": total_citations,
        "unique_citations": len(cite_counts),
        "most_cited": [
            {"title": cite_titles[k], "count": n}
            for k, n in cite_counts.most_common(max(0, top_cited))
        ],
        "answer_chars": {
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
            "mean": round(sum(lengths) / len(lengths), 2) if lengths else None,
        },
        "llm_calls_total": _totals(runs, "llm_calls"),
        "retrieval_source_total": _totals(runs, "retrieval_source_counts"),
    }
