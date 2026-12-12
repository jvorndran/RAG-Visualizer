"""Exact repeat groups retain original generated chunk positions."""

from unravel.services.chunk_diagnostics import get_chunk_repeat_groups
from unravel.services.chunking import Chunk


def test_repeat_groups_preserve_first_occurrence_order_and_raw_text():
    texts = ["Café\n", "", "unique", "Café\n", "", "café\n", "Café\n", "Cafe\u0301\n"]
    chunks = [Chunk(text, -1, -1, {}) for text in texts]
    assert get_chunk_repeat_groups(chunks) == [
        {"first_chunk": 1, "chunks": [1, 4, 7], "copies": 3, "characters": 5},
        {"first_chunk": 2, "chunks": [2, 5], "copies": 2, "characters": 0},
    ]
    assert [chunk.text for chunk in chunks] == texts


def test_unique_single_and_empty_sets_have_no_repeat_groups():
    for texts in [[], [""], ["a", "A", "a ", " a", "a\n"]]:
        assert get_chunk_repeat_groups([Chunk(text, 0, 1, {}) for text in texts]) == []
