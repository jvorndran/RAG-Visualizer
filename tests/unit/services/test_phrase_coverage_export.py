"""Phrase exports preserve the complete-run comparison and missing ranks."""

import json

from tests.unit.services.test_phrase_coverage import snapshot
from unravel.services.retrieval.export import serialize_phrase_coverage


def test_export_preserves_phrase_order_counts_unicode_and_missing_ranks():
    baseline = snapshot(["Straße Straße private text", "lost", "blue"])
    current = snapshot(["blue", "strasse", "new"])
    encoded = serialize_phrase_coverage(baseline, current, " Straße \nSTRASSE\nlost\nnew\nabsent")
    payload = json.loads(encoded)
    assert payload == {
        "schema_version": 1, "scope": "full_phrase_coverage",
        "matching": "casefolded_literal_substring_within_chunk",
        "baseline": {"query": "query", "strategy": "DenseRetriever"},
        "current": {"query": "query", "strategy": "DenseRetriever"},
        "count": 4,
        "phrases": [
            {"phrase": "Straße", "baseline_chunks": 1, "current_chunks": 1,
             "chunk_change": 0, "baseline_first_rank": 1, "current_first_rank": 2,
             "first_rank_change": -1},
            {"phrase": "lost", "baseline_chunks": 1, "current_chunks": 0,
             "chunk_change": -1, "baseline_first_rank": 2, "current_first_rank": None,
             "first_rank_change": None},
            {"phrase": "new", "baseline_chunks": 0, "current_chunks": 1,
             "chunk_change": 1, "baseline_first_rank": None, "current_first_rank": 3,
             "first_rank_change": None},
            {"phrase": "absent", "baseline_chunks": 0, "current_chunks": 0,
             "chunk_change": 0, "baseline_first_rank": None, "current_first_rank": None,
             "first_rank_change": None},
        ],
    }
    assert "Straße" in encoded and "private text" not in encoded
    assert "score" not in encoded and encoded.endswith("\n")
    assert serialize_phrase_coverage(
        baseline, current, " Straße \nSTRASSE\nlost\nnew\nabsent"
    ) == encoded


def test_empty_phrases_and_empty_runs_export_defined_results():
    empty = snapshot([])
    assert json.loads(serialize_phrase_coverage(empty, empty, " \n\t"))["phrases"] == []
    payload = json.loads(serialize_phrase_coverage(empty, empty, "é\né\n[a].*"))
    assert payload["count"] == 3
    assert all(row["baseline_chunks"] == row["current_chunks"] == 0 for row in payload["phrases"])
    assert all(row["first_rank_change"] is None for row in payload["phrases"])
