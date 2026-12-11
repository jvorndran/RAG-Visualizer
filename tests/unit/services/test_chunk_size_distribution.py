import pytest

from unravel.services.chunk_diagnostics import get_chunk_size_distribution
from unravel.services.chunking import Chunk


def chunks_with_sizes(sizes):
    return [Chunk("é" * size, -1, -1, {"size": 999}) for size in sizes]


def test_distribution_uses_inclusive_nonoverlapping_raw_character_bins():
    assert get_chunk_size_distribution(chunks_with_sizes([0, 1, 2, 3, 9]), 5) == [
        {"range": "0–1", "chunks": 2},
        {"range": "2–3", "chunks": 2},
        {"range": "4–5", "chunks": 0},
        {"range": "6–7", "chunks": 0},
        {"range": "8–9", "chunks": 1},
    ]


def test_distribution_handles_empty_zero_and_fewer_sizes_than_requested_bins():
    assert get_chunk_size_distribution([], 10) == []
    assert get_chunk_size_distribution(chunks_with_sizes([0, 0]), 10) == [
        {"range": "0–0", "chunks": 2},
    ]
    assert get_chunk_size_distribution(chunks_with_sizes([1, 1]), 10) == [
        {"range": "0–0", "chunks": 0}, {"range": "1–1", "chunks": 2},
    ]


def test_distribution_covers_every_size_once_for_each_supported_bucket_count():
    sizes = list(range(101)) + [0, 50, 100]
    chunks = chunks_with_sizes(sizes)
    for count in [5, 10, 20]:
        rows = get_chunk_size_distribution(chunks, count)
        assert len(rows) <= count
        assert sum(row["chunks"] for row in rows) == len(sizes)
        previous = -1
        for row in rows:
            low, high = map(int, row["range"].split("–"))
            assert low == previous + 1
            assert row["chunks"] == sum(low <= size <= high for size in sizes)
            previous = high
        assert previous >= max(sizes)
    assert [len(chunk.text) for chunk in chunks] == sizes


@pytest.mark.parametrize("count", [0, -1, 101, True, 1.5])
def test_distribution_rejects_invalid_bucket_counts(count):
    with pytest.raises(ValueError):
        get_chunk_size_distribution([], count)
