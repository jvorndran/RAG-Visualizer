"""Exact boundary matches must not infer source positions or normalize text."""

import random

from unravel.services.chunk_diagnostics import get_chunk_boundary_overlaps
from unravel.services.chunking import Chunk


def chunks_for(texts):
    return [Chunk(text, -1, -1, {"untouched": i}) for i, text in enumerate(texts)]


def test_boundaries_keep_adjacency_original_numbers_and_raw_text():
    chunks = chunks_for(["prefix Café\n ", "Café\n rest", "rest", "", "rest"])
    assert get_chunk_boundary_overlaps(chunks) == [
        {"left_chunk": 1, "right_chunk": 2, "overlap_characters": 6},
        {"left_chunk": 2, "right_chunk": 3, "overlap_characters": 4},
        {"left_chunk": 3, "right_chunk": 4, "overlap_characters": 0},
        {"left_chunk": 4, "right_chunk": 5, "overlap_characters": 0},
    ]
    assert [chunk.metadata for chunk in chunks] == [{"untouched": i} for i in range(5)]
    assert get_chunk_boundary_overlaps([]) == []
    assert get_chunk_boundary_overlaps(chunks[:1]) == []


def test_overlap_is_longest_suffix_prefix_including_whole_chunks_and_whitespace():
    for left, right, expected in [
        ("abababa", "ababa!", 5), ("same", "same", 4), ("ends abc", "abc", 3),
        ("abc", "abc extra", 3), ("prefix X suffix", "X suffix extra", 8),
        ("Café", "café", 0), ("é", "e\u0301", 0), ("ends ", " starts", 1),
        ("<p>", "<p>tail", 3), ("a\x00", "\x00b", 1), ("", "", 0),
        ("a" * 20000 + "b", "a" * 20000 + "c", 0),
    ]:
        assert get_chunk_boundary_overlaps(chunks_for([left, right]))[0][
            "overlap_characters"
        ] == expected


def test_boundary_matching_agrees_with_exhaustive_suffix_oracle():
    rng = random.Random(17)
    for _ in range(400):
        left = "".join(rng.choices("ab é\n\x00", k=rng.randrange(30)))
        right = "".join(rng.choices("ab é\n\x00", k=rng.randrange(30)))
        expected = max([0] + [
            size for size in range(1, min(len(left), len(right)) + 1)
            if left[-size:] == right[:size]
        ])
        assert get_chunk_boundary_overlaps(chunks_for([left, right]))[0][
            "overlap_characters"
        ] == expected
