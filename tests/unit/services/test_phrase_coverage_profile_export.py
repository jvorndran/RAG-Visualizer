"""Depth exports keep full-run coverage and the requested phrase denominator."""

import json
from dataclasses import replace

from tests.unit.services.test_phrase_coverage import snapshot
from unravel.services.retrieval.export import serialize_phrase_coverage_profile


def test_depth_export_preserves_phrases_labels_unequal_prefixes_and_counts():
    baseline = replace(snapshot(["Straße private text", "lost", "blue"]), query="before")
    current = replace(snapshot(["blue", "strasse"]), query="after", strategy="BM25Retriever")
    phrases = " Straße \nSTRASSE\nlost\nblue\nabsent\n"
    encoded = serialize_phrase_coverage_profile(baseline, current, phrases)
    assert json.loads(encoded) == {
        "schema_version": 1,
        "scope": "full_phrase_coverage_profile",
        "matching": "casefolded_literal_substring_within_chunk",
        "baseline": {"query": "before", "strategy": "DenseRetriever"},
        "current": {"query": "after", "strategy": "BM25Retriever"},
        "phrases": ["Straße", "lost", "blue", "absent"],
        "phrase_count": 4,
        "count": 3,
        "profile": [
            {"depth": 1, "phrases": 4, "baseline_covered": 1, "current_covered": 1,
             "shared_covered": 0, "gained": 1, "lost": 1},
            {"depth": 2, "phrases": 4, "baseline_covered": 2, "current_covered": 2,
             "shared_covered": 1, "gained": 1, "lost": 1},
            {"depth": 3, "phrases": 4, "baseline_covered": 3, "current_covered": 2,
             "shared_covered": 2, "gained": 0, "lost": 1},
        ],
    }
    assert "Straße" in encoded and "private text" not in encoded
    assert "score" not in encoded and "chunks" not in json.loads(encoded)
    assert encoded.endswith("\n")
    assert serialize_phrase_coverage_profile(baseline, current, phrases) == encoded


def test_depth_export_keeps_literal_unicode_and_empty_current_semantics():
    baseline = snapshot(["é [a].*", "e\u0301"])
    payload = json.loads(serialize_phrase_coverage_profile(
        baseline, snapshot([]), "é\ne\u0301\n[a].*\nabsent"
    ))
    assert payload["phrases"] == ["é", "e\u0301", "[a].*", "absent"]
    assert payload["phrase_count"] == 4
    assert [row["baseline_covered"] for row in payload["profile"]] == [2, 3]
    assert [row["lost"] for row in payload["profile"]] == [2, 3]
    assert all(row["current_covered"] == row["shared_covered"] == row["gained"] == 0
               for row in payload["profile"])


def test_empty_phrases_and_empty_snapshots_have_defined_export_shapes():
    run = snapshot(["red"])
    blank = json.loads(serialize_phrase_coverage_profile(run, run, " \n\t"))
    assert blank["phrases"] == blank["profile"] == []
    assert blank["count"] == blank["phrase_count"] == 0
    empty = json.loads(serialize_phrase_coverage_profile(snapshot([]), snapshot([]), "red"))
    assert empty["phrases"] == ["red"] and empty["phrase_count"] == 1
    assert empty["count"] == 0 and empty["profile"] == []
