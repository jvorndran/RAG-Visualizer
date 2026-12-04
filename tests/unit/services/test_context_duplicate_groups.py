"""Exact-text groups locate every repeated copy without changing snapshots."""

from unravel.services.retrieval.comparison import context_duplicate_groups

from .test_context_redundancy import snapshot


def test_groups_keep_first_occurrence_order_ranks_ids_and_raw_text():
    run = snapshot(["é\n🙂", "x", "é\n🙂", "unique", "x", "é\n🙂"])
    before = run.chunks
    assert context_duplicate_groups(run) == [
        {"Text": "é\n🙂", "Ranks": [1, 3, 6], "Chunk IDs": [0, 2, 5],
         "Copies": 3, "Repeated characters": 6},
        {"Text": "x", "Ranks": [2, 5], "Chunk IDs": [1, 4],
         "Copies": 2, "Repeated characters": 1},
    ]
    assert run.chunks == before


def test_groups_preserve_empty_text_case_spaces_and_unicode_form():
    assert context_duplicate_groups(snapshot(["A", "a", "a ", "é", "e\u0301"])) == []
    assert context_duplicate_groups(snapshot(["", " ", ""])) == [
        {"Text": "", "Ranks": [1, 3], "Chunk IDs": [0, 2],
         "Copies": 2, "Repeated characters": 0},
    ]
    assert context_duplicate_groups(snapshot([])) == []
