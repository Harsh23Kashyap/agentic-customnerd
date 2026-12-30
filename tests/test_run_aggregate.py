import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent.run_aggregate import aggregate_run_results

R = [
 {"end_output":"Answer one","confidence":"high","agent_domain":"DietNerd","agent_mode":"agentic","citations_obj":[{"title":"A","doi":"10.1/a"},{"title":"B","url":"https://x.org/b"}],"llm_calls":{"gpt":2},"retrieval_source_counts":{"pubmed":5}},
 {"end_output":"Answer two is longer","confidence":"low","agent_domain":"DietNerd","agent_mode":"agentic","citations_obj":[{"title":"A again","doi":"https://doi.org/10.1/A"}],"llm_calls":{"gpt":1,"mini":3},"retrieval_source_counts":{"pubmed":2,"web":1}},
 {"end_output":"","confidence":"","agent_domain":"CloudNerd","agent_mode":"linear","citations_obj":[]},
 "junk",
]

def test_counts_and_empty_runs():
    r = aggregate_run_results(R)
    assert r["runs"] == 3 and r["empty_answers"] == 1 and r["answers_with_citations"] == 2

def test_confidence_domain_mode_breakdowns():
    r = aggregate_run_results(R)
    assert r["by_confidence"] == {"high":1,"low":1,"unknown":1}
    assert r["by_domain"]["DietNerd"] == 2 and r["by_mode"]["agentic"] == 2

def test_unique_citations_dedupe_by_doi():
    r = aggregate_run_results(R)
    assert r["unique_citations"] == 2 and r["total_citations"] == 3
    assert r["most_cited"][0]["count"] == 2

def test_usage_totals():
    r = aggregate_run_results(R)
    assert r["llm_calls_total"] == {"gpt":3,"mini":3}
    assert r["retrieval_source_total"] == {"pubmed":7,"web":1}

def test_answer_length_stats():
    r = aggregate_run_results(R)
    assert r["answer_chars"]["max"] == len("Answer two is longer") and r["answer_chars"]["min"] == 0

def test_empty_input():
    r = aggregate_run_results([])
    assert r["runs"] == 0 and r["unique_citations"] == 0 and r["answer_chars"]["mean"] is None
