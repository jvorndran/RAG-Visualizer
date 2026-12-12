"""Local diagnostics over raw generated chunk text."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence

    from unravel.services.chunking import Chunk


class ChunkSizeRow(TypedDict):
    chunk: int
    characters: int
    words: int
    duplicate_of: int | None
    start_index: int
    end_index: int


class ChunkBoundaryRow(TypedDict):
    left_chunk: int
    right_chunk: int
    overlap_characters: int


class ChunkSizeBin(TypedDict):
    range: str
    chunks: int


class ChunkRepeatGroup(TypedDict):
    first_chunk: int
    chunks: list[int]
    copies: int
    characters: int


def get_chunk_repeat_groups(chunks: Sequence[Chunk]) -> list[ChunkRepeatGroup]:
    """Group exact raw-text copies in first-occurrence order without changing chunks."""
    positions: dict[str, list[int]] = {}
    for number, chunk in enumerate(chunks, start=1):
        positions.setdefault(chunk.text, []).append(number)
    return [
        {"first_chunk": numbers[0], "chunks": numbers,
         "copies": len(numbers), "characters": len(text)}
        for text, numbers in positions.items() if len(numbers) > 1
    ]


def get_chunk_size_distribution(
    chunks: Sequence[Chunk], bucket_count: int = 10,
) -> list[ChunkSizeBin]:
    """Count raw characters in up to bucket_count equal-width inclusive bins."""
    if type(bucket_count) is not int or not 1 <= bucket_count <= 100:
        raise ValueError("Bucket count must be an integer from 1 to 100.")
    if not chunks:
        return []
    sizes = [len(chunk.text) for chunk in chunks]
    span = max(sizes) + 1
    width = (span + bucket_count - 1) // bucket_count
    counts = [0] * ((span + width - 1) // width)
    for size in sizes:
        counts[size // width] += 1
    return [
        {"range": f"{index * width}–{(index + 1) * width - 1}", "chunks": count}
        for index, count in enumerate(counts)
    ]


def get_chunk_boundary_overlaps(chunks: Sequence[Chunk]) -> list[ChunkBoundaryRow]:
    """Measure exact suffix/prefix matches between adjacent generated chunks."""
    return [
        {"left_chunk": i, "right_chunk": i + 1,
         "overlap_characters": _suffix_prefix_overlap(left.text, right.text)}
        for i, (left, right) in enumerate(zip(chunks, chunks[1:]), start=1)
    ]


def _suffix_prefix_overlap(left: str, right: str) -> int:
    """Use prefix fallback links to avoid quadratic scans of repetitive text."""
    limit = min(len(left), len(right))
    if not limit:
        return 0
    pattern = right[:limit]
    prefix = [0] * limit
    for i in range(1, limit):
        matched = prefix[i - 1]
        while matched and pattern[i] != pattern[matched]:
            matched = prefix[matched - 1]
        if pattern[i] == pattern[matched]:
            matched += 1
        prefix[i] = matched

    matched = 0
    for character in left[-limit:]:
        while matched and (matched == limit or character != pattern[matched]):
            matched = prefix[matched - 1]
        if character == pattern[matched]:
            matched += 1
    return matched


def serialize_chunk_size_rows(
    rows: Sequence[ChunkSizeRow], total_chunks: int,
    minimum_characters: int | None = None, maximum_characters: int | None = None,
) -> str:
    """Keep diagnostic rows and the scope used to select them in one snapshot."""
    return json.dumps({
        "schema_version": 1,
        "scope": "visible_chunk_diagnostics",
        "total_chunks": total_chunks,
        "filters": {
            "minimum_characters": minimum_characters,
            "maximum_characters": maximum_characters,
        },
        "count": len(rows),
        "chunks": list(rows),
    }, ensure_ascii=False, indent=2) + "\n"


def get_chunk_size_rows(chunks: Sequence[Chunk]) -> list[ChunkSizeRow]:
    """Keep original ordering and identify exact repeats without changing chunks."""
    first_seen: dict[str, int] = {}
    rows: list[ChunkSizeRow] = []
    for number, chunk in enumerate(chunks, start=1):
        rows.append({
            "chunk": number,
            "characters": len(chunk.text),
            "words": len(chunk.text.split()),
            "duplicate_of": first_seen.get(chunk.text),
            "start_index": chunk.start_index,
            "end_index": chunk.end_index,
        })
        first_seen.setdefault(chunk.text, number)
    return rows
