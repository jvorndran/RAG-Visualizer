"""Local inspection of generated chunk text without changing the pipeline."""

import hashlib
import json
from collections import Counter
from difflib import unified_diff
from typing import Any

import streamlit as st


def chunk_element_types(chunk: Any) -> set[str]:
    """Read available element labels, including chunks containing multiple types."""
    value = getattr(chunk, "metadata", {}).get("element_type")
    if isinstance(value, str):
        return {value} if value else set()
    if isinstance(value, (list, tuple, set)):
        return {label for label in value if isinstance(label, str) and label}
    return set()


def chunk_sections(chunk: Any) -> set[str]:
    """Read reported section headings, with legacy Markdown headers as a fallback."""
    metadata = getattr(chunk, "metadata", {})
    value = metadata.get("section_hierarchy", [metadata.get(f"Header {i}") for i in range(1, 7)])
    if isinstance(value, str):
        return {value} if value else set()
    if isinstance(value, (list, tuple, set)):
        return {heading for heading in value if isinstance(heading, str) and heading}
    return set()


def chunk_pages(chunk: Any) -> set[int]:
    """Read positive source page numbers, including Docling multi-page chunks."""
    metadata = getattr(chunk, "metadata", {})
    value = metadata.get("page_no", metadata.get("page_number", metadata.get("page")))
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return {page for page in values if type(page) is int and page > 0}


def chunk_source_start(chunk: Any) -> int | None:
    """Read a nonnegative integer start only when the reported span is ordered."""
    start, end = getattr(chunk, "start_index", None), getattr(chunk, "end_index", None)
    if type(start) is int and type(end) is int and 0 <= start <= end:
        return start
    return None


def matching_chunk_indices(
    chunks: list[Any], query: str, min_characters: int = 0, max_characters: int | None = None,
    repeated_text_only: bool = False,
    sort_order: str = "Original order",
    element_types: list[str] | None = None,
    sections: list[str] | None = None,
    pages: list[int] | None = None,
    unique_text_only: bool = False,
    excluded_text: str = "",
    min_chunk_number: int = 1,
    max_chunk_number: int | None = None,
    min_words: int = 0,
    max_words: int | None = None,
    case_sensitive: bool = False,
    min_lines: int = 0,
    max_lines: int | None = None,
    all_search_terms: bool = False,
    min_occurrences: int = 1,
    max_occurrences: int | None = None,
    min_source_start: int | None = None,
    max_source_start: int | None = None,
    any_search_terms: bool = False,
    whole_words: bool = False,
    min_source_end: int | None = None,
    max_source_end: int | None = None,
    excluded_element_types: list[str] | None = None,
    excluded_sections: list[str] | None = None,
) -> list[int]:
    """Return original indices matching text, size, and optional exact-repeat filters."""
    needle = query.strip() if case_sensitive else query.strip().casefold()
    excluded_needle = excluded_text.strip() if case_sensitive else excluded_text.strip().casefold()
    needles = needle.split() if all_search_terms or any_search_terms else [needle]
    text_counts = (
        Counter(chunk.text for chunk in chunks)
        if repeated_text_only or min_occurrences > 1 or max_occurrences is not None
        or sort_order in ("Most repeated first", "Least repeated first")
        else None
    )
    word_counts = (
        [len(chunk.text.split()) for chunk in chunks]
        if min_words or max_words is not None
        or sort_order in ("Fewest words first", "Most words first") else None
    )
    line_counts = (
        [len(chunk.text.splitlines()) for chunk in chunks]
        if min_lines or max_lines is not None
        or sort_order in ("Fewest lines first", "Most lines first") else None
    )
    source_starts = (
        [chunk_source_start(chunk) for chunk in chunks]
        if min_source_start is not None or max_source_start is not None else None
    )
    source_ends = (
        [chunk.end_index if chunk_source_start(chunk) is not None else None for chunk in chunks]
        if min_source_end is not None or max_source_end is not None else None
    )
    indices = [
        index for index, chunk in enumerate(chunks)
        if len(chunk.text) >= min_characters
        and (source_ends is None or (
            source_ends[index] is not None
            and (min_source_end is None or source_ends[index] >= min_source_end)
            and (max_source_end is None or source_ends[index] <= max_source_end)
        ))
        and (source_starts is None or (
            source_starts[index] is not None
            and (min_source_start is None or source_starts[index] >= min_source_start)
            and (max_source_start is None or source_starts[index] <= max_source_start)
        ))
        and (
            line_counts is None or (
                line_counts[index] >= min_lines
                and (max_lines is None or line_counts[index] <= max_lines)
            )
        )
        and (
            word_counts is None or (
                word_counts[index] >= min_words
                and (max_words is None or word_counts[index] <= max_words)
            )
        )
        and index + 1 >= min_chunk_number
        and (max_chunk_number is None or index + 1 <= max_chunk_number)
        and (max_characters is None or len(chunk.text) <= max_characters)
        and matches_chunk_search(
            chunk.text, needles, case_sensitive, whole_words,
            any_search_terms and not all_search_terms,
        )
        and (not excluded_needle or excluded_needle not in (
            chunk.text if case_sensitive else chunk.text.casefold()
        ))
        and (not repeated_text_only or text_counts[chunk.text] > 1)
        and (text_counts is None or (
            text_counts[chunk.text] >= min_occurrences
            and (max_occurrences is None or text_counts[chunk.text] <= max_occurrences)
        ))
        and not chunk_element_types(chunk).intersection(excluded_element_types or [])
        and not chunk_sections(chunk).intersection(excluded_sections or [])
        and (not element_types or chunk_element_types(chunk).intersection(element_types))
        and (not sections or chunk_sections(chunk).intersection(sections))
        and (not pages or chunk_pages(chunk).intersection(pages))
    ]
    if unique_text_only:
        first_by_text: dict[str, int] = {}
        for index in indices:
            first_by_text.setdefault(chunks[index].text, index)
        indices = list(first_by_text.values())
    if sort_order == "Shortest first":
        indices.sort(key=lambda index: len(chunks[index].text))
    elif sort_order == "Longest first":
        indices.sort(key=lambda index: -len(chunks[index].text))
    elif sort_order in ("Fewest words first", "Most words first"):
        indices.sort(key=lambda index: word_counts[index], reverse=sort_order == "Most words first")
    elif sort_order in ("Fewest lines first", "Most lines first"):
        indices.sort(key=lambda index: line_counts[index], reverse=sort_order == "Most lines first")
    elif sort_order in ("Most repeated first", "Least repeated first"):
        indices.sort(
            key=lambda index: text_counts[chunks[index].text],
            reverse=sort_order == "Most repeated first",
        )
    elif sort_order in ("Text ascending", "Text descending"):
        indices.sort(key=lambda index: chunks[index].text, reverse=sort_order == "Text descending")
    elif sort_order in ("Earliest source position first", "Latest source position first"):
        positions = {index: chunk_source_start(chunks[index]) for index in indices}
        direction = -1 if sort_order == "Latest source position first" else 1
        indices.sort(key=lambda index: (
            positions[index] is None,
            direction * positions[index] if positions[index] is not None else 0,
        ))
    return indices


def matches_chunk_search(
    text: str, terms: list[str], case_sensitive: bool, whole_words: bool, any_term: bool,
) -> bool:
    """Compare folded text while checking word boundaries in the original string."""
    comparison = text if case_sensitive else text.casefold()
    match_terms = any if any_term and terms else all
    if not whole_words:
        return match_terms(term in comparison for term in terms)
    original_positions = {0: 0}
    folded_end = 0
    for original_end, character in enumerate(text, 1):
        folded_end += len(character if case_sensitive else character.casefold())
        original_positions[folded_end] = original_end

    def matches_term(term: str) -> bool:
        if not term:
            return True
        start = comparison.find(term)
        while start != -1:
            original_start = original_positions.get(start)
            original_end = original_positions.get(start + len(term))
            if original_start is not None and original_end is not None:
                before = text[original_start - 1] if original_start else ""
                after = text[original_end] if original_end < len(text) else ""
                if not (before.isalnum() or before == "_" or after.isalnum() or after == "_"):
                    return True
            start = comparison.find(term, start + 1)
        return False

    return match_terms(matches_term(term) for term in terms)


def serialize_chunk_selection(
    chunks: list[Any], query: str, document_name: str | None,
    min_characters: int = 0, max_characters: int | None = None,
    repeated_text_only: bool = False,
    sort_order: str = "Original order",
    element_types: list[str] | None = None,
    sections: list[str] | None = None,
    pages: list[int] | None = None,
    unique_text_only: bool = False,
    excluded_text: str = "",
    min_chunk_number: int = 1,
    max_chunk_number: int | None = None,
    min_words: int = 0,
    max_words: int | None = None,
    case_sensitive: bool = False,
    min_lines: int = 0,
    max_lines: int | None = None,
    all_search_terms: bool = False,
    min_occurrences: int = 1,
    max_occurrences: int | None = None,
    min_source_start: int | None = None,
    max_source_start: int | None = None,
    any_search_terms: bool = False,
    whole_words: bool = False,
    min_source_end: int | None = None,
    max_source_end: int | None = None,
    excluded_element_types: list[str] | None = None,
    excluded_sections: list[str] | None = None,
) -> str:
    """Export matching text and offsets; exclude arbitrary metadata and configuration."""
    indices = matching_chunk_indices(
        chunks, query, min_characters, max_characters, repeated_text_only, sort_order,
        element_types, sections, pages, unique_text_only, excluded_text,
        min_chunk_number, max_chunk_number, min_words, max_words, case_sensitive,
        min_lines, max_lines, all_search_terms, min_occurrences, max_occurrences,
        min_source_start, max_source_start, any_search_terms, whole_words,
        min_source_end, max_source_end, excluded_element_types, excluded_sections
    )
    payload = {
        "schema_version": 1,
        "document": document_name,
        "search_text": query.strip(),
        "excluded_text": excluded_text.strip(),
        "min_chunk_number": min_chunk_number,
        "max_chunk_number": max_chunk_number,
        "case_sensitive": case_sensitive,
        "all_search_terms": all_search_terms,
        "any_search_terms": any_search_terms,
        "whole_words": whole_words,
        "min_occurrences": min_occurrences,
        "max_occurrences": max_occurrences,
        "min_source_start": min_source_start,
        "max_source_start": max_source_start,
        "min_source_end": min_source_end,
        "max_source_end": max_source_end,
        "min_words": min_words,
        "max_words": max_words,
        "min_lines": min_lines,
        "max_lines": max_lines,
        "min_characters": min_characters,
        "max_characters": max_characters,
        "repeated_text_only": repeated_text_only,
        "sort_order": sort_order,
        "excluded_element_types": excluded_element_types or [],
        "excluded_sections": excluded_sections or [],
        "element_types": element_types or [],
        "sections": sections or [],
        "pages": pages or [],
        "unique_text_only": unique_text_only,
        "total_chunks": len(chunks),
        "count": len(indices),
        "chunks": [
            {
                "chunk_number": index + 1,
                "text": chunks[index].text,
                "start_index": chunks[index].start_index,
                "end_index": chunks[index].end_index,
            }
            for index in indices
        ],
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def serialize_chunk_text(chunks: list[Any], indices: list[int]) -> str:
    """Bundle full raw text in inspection order with original chunk numbers."""
    return "\n\n---\n\n".join(f"Chunk {index + 1}\n\n{chunks[index].text}" for index in indices)


def serialize_chunk_jsonl(
    chunks: list[Any], indices: list[int], document_name: str | None,
) -> str:
    """Write one raw chunk record per line in inspection order."""
    return "".join(
        json.dumps({
            "schema_version": 1,
            "document": document_name,
            "chunk_number": index + 1,
            "text": chunks[index].text,
            "start_index": chunks[index].start_index,
            "end_index": chunks[index].end_index,
        }, ensure_ascii=False, allow_nan=False) + "\n"
        for index in indices
    )


def render_chunk_explorer(
    chunks: list[Any], state_key: str, document_name: str | None = None,
    source_text: str | None = None,
) -> None:
    """Inspect complete raw text, source offsets, and metadata for matching chunks."""
    with st.expander("Explore chunk text", expanded=False):
        query = st.text_input(
            "Search chunk text",
            key=f"chunk_explorer_search_{state_key}",
            help="Literal substring search across the generated raw chunk text.",
        )
        excluded_text = st.text_input(
            "Exclude chunk text",
            key=f"chunk_explorer_exclude_{state_key}",
            help=(
                "Hide chunks containing this literal substring. "
                "Surrounding search whitespace is ignored; leave empty to exclude nothing."
            ),
        )
        case_sensitive = st.checkbox(
            "Case-sensitive text matching",
            key=f"chunk_explorer_case_sensitive_{state_key}",
            help="Match case in search and exclusion. Off by default; no Unicode normalization.",
        )
        search_mode = st.radio(
            "Search text matching", options=["Literal phrase", "All terms", "Any term"],
            horizontal=True, key=f"chunk_explorer_search_mode_{state_key}",
            help=(
                "Match one literal phrase, every whitespace-delimited term, or any term. "
                "Terms are literal substrings in any order. Empty searches match all chunks. "
                "Exclusion stays one substring."
            ),
        )
        whole_words = st.checkbox(
            "Match whole words",
            key=f"chunk_explorer_whole_words_{state_key}",
            help=(
                "Require search phrases or terms to have no adjacent Unicode alphanumeric "
                "character or underscore in the original text. Exclusion stays a substring."
            ),
        )
        all_search_terms = search_mode == "All terms"
        any_search_terms = search_mode == "Any term"
        minimum_column, maximum_column = st.columns(2)
        with minimum_column:
            min_characters = st.number_input(
                "Minimum characters", min_value=0, value=0, step=1,
                key=f"chunk_explorer_min_characters_{state_key}",
                help="Inclusive raw-text characters, including whitespace; not a token count.",
            ) or 0
        with maximum_column:
            max_characters = st.number_input(
                "Maximum characters", min_value=0, value=None, step=1,
                placeholder="No limit", key=f"chunk_explorer_max_characters_{state_key}",
                help="Inclusive raw-text character count. Leave empty for no upper bound.",
            )
        first_column, last_column = st.columns(2)
        with first_column:
            min_chunk_number = st.number_input(
                "First chunk number", min_value=1, max_value=max(1, len(chunks)),
                value=1, step=1, key=f"chunk_explorer_first_number_{state_key}",
                help="Inclusive original chunk number, before filtering and sorting.",
            )
        with last_column:
            max_chunk_number = st.number_input(
                "Last chunk number", min_value=1, max_value=max(1, len(chunks)),
                value=None, step=1, placeholder="Through last chunk",
                key=f"chunk_explorer_last_number_{state_key}",
                help="Inclusive original chunk number. Leave empty for the document end.",
            )
        minimum_source_column, maximum_source_column = st.columns(2)
        with minimum_source_column:
            min_source_start = st.number_input(
                "Minimum source start", min_value=0, value=None, step=1,
                placeholder="No limit", key=f"chunk_explorer_min_source_start_{state_key}",
                help=(
                    "Inclusive reported start offset in zero-based characters; "
                    "no source-length check."
                ),
            )
        with maximum_source_column:
            max_source_start = st.number_input(
                "Maximum source start", min_value=0, value=None, step=1,
                placeholder="No limit", key=f"chunk_explorer_max_source_start_{state_key}",
                help=(
                    "Inclusive start offset. Active bounds exclude invalid "
                    "or reversed integer spans."
                ),
            )
        minimum_end_column, maximum_end_column = st.columns(2)
        with minimum_end_column:
            min_source_end = st.number_input(
                "Minimum source end", min_value=0, value=None, step=1,
                placeholder="No limit", key=f"chunk_explorer_min_source_end_{state_key}",
                help="Inclusive bound on the reported end-exclusive character offset.",
            )
        with maximum_end_column:
            max_source_end = st.number_input(
                "Maximum source end", min_value=0, value=None, step=1,
                placeholder="No limit", key=f"chunk_explorer_max_source_end_{state_key}",
                help="Invalid or reversed integer spans are excluded; no source-length check.",
            )
        minimum_words_column, maximum_words_column = st.columns(2)
        with minimum_words_column:
            min_words = st.number_input(
                "Minimum words", min_value=0, value=0, step=1,
                key=f"chunk_explorer_min_words_{state_key}",
                help="Inclusive count of whitespace-delimited words; not model tokens.",
            ) or 0
        with maximum_words_column:
            max_words = st.number_input(
                "Maximum words", min_value=0, value=None, step=1, placeholder="No limit",
                key=f"chunk_explorer_max_words_{state_key}",
                help="Inclusive whitespace-delimited word count. Leave empty for no upper bound.",
            )
        minimum_lines_column, maximum_lines_column = st.columns(2)
        with minimum_lines_column:
            min_lines = st.number_input(
                "Minimum lines", min_value=0, value=0, step=1,
                key=f"chunk_explorer_min_lines_{state_key}",
                help=(
                    "Inclusive raw-text line count using Python splitlines. Empty text has "
                    "zero lines; a trailing line break adds no extra line."
                ),
            ) or 0
        with maximum_lines_column:
            max_lines = st.number_input(
                "Maximum lines", min_value=0, value=None, step=1, placeholder="No limit",
                key=f"chunk_explorer_max_lines_{state_key}",
                help="Inclusive raw-text line count. Leave empty for no upper bound.",
            )
        minimum_repeat_column, maximum_repeat_column = st.columns(2)
        with minimum_repeat_column:
            min_occurrences = st.number_input(
                "Minimum occurrences", min_value=1, value=1, step=1,
                key=f"chunk_explorer_min_occurrences_{state_key}",
                help="Inclusive exact raw-text count across all generated chunks, before filters.",
            )
        with maximum_repeat_column:
            max_occurrences = st.number_input(
                "Maximum occurrences", min_value=1, value=None, step=1, placeholder="No limit",
                key=f"chunk_explorer_max_occurrences_{state_key}",
                help="Inclusive count before filters or deduplication; case and whitespace matter.",
            )
        repeated_text_only = st.checkbox(
            "Repeated text only",
            key=f"chunk_explorer_repeated_text_{state_key}",
            help=(
                "Include every occurrence of text found in multiple generated chunks. "
                "Raw text must match exactly, including case, whitespace, and empty text."
            ),
        )
        unique_text_only = st.checkbox(
            "One chunk per exact text",
            key=f"chunk_explorer_unique_text_{state_key}",
            help=(
                "Keep the first matching occurrence in original document order for each "
                "exact raw text, including case and whitespace. Applies only to inspection "
                "and downloads; generated chunks remain unchanged."
            ),
        )
        element_types = st.multiselect(
            "Element types",
            options=sorted({label for chunk in chunks for label in chunk_element_types(chunk)}),
            key=f"chunk_explorer_element_types_{state_key}",
            help=(
                "Match any selected metadata label, such as table or code. "
                "Leave empty to include all chunks, including those without element metadata."
            ),
        )
        excluded_element_types = st.multiselect(
            "Exclude element types",
            options=sorted({label for chunk in chunks for label in chunk_element_types(chunk)}),
            key=f"chunk_explorer_excluded_types_{state_key}",
            help=(
                "Hide chunks with any selected reported type, including mixed-type chunks. "
                "Chunks without type metadata remain eligible."
            ),
        )
        sections = st.multiselect(
            "Sections",
            options=sorted({heading for chunk in chunks for heading in chunk_sections(chunk)}),
            key=f"chunk_explorer_sections_{state_key}",
            help=(
                "Match any selected heading in the reported section hierarchy or legacy "
                "Markdown headers. Leave empty to include chunks without section metadata."
            ),
        )
        excluded_sections = st.multiselect(
            "Exclude sections",
            options=sorted({heading for chunk in chunks for heading in chunk_sections(chunk)}),
            key=f"chunk_explorer_excluded_sections_{state_key}",
            help=(
                "Hide chunks with any selected heading in their reported hierarchy or legacy "
                "Markdown headers. Labels match exactly; chunks without headings remain eligible."
            ),
        )
        pages = st.multiselect(
            "Source pages",
            options=sorted({page for chunk in chunks for page in chunk_pages(chunk)}),
            key=f"chunk_explorer_pages_{state_key}",
            help=(
                "Match any selected reported source page, including multi-page chunks. "
                "Leave empty to include chunks without page metadata."
            ),
        )
        sort_order = st.radio(
            "Order matching chunks",
            options=[
                "Original order", "Shortest first", "Longest first",
                "Fewest words first", "Most words first", "Fewest lines first", "Most lines first",
                "Most repeated first", "Least repeated first",
                "Text ascending", "Text descending",
                "Earliest source position first", "Latest source position first",
            ],
            horizontal=True,
            key=f"chunk_explorer_sort_{state_key}",
            help=(
                "Sort by raw characters, whitespace-delimited words, or splitlines counts. "
                "Repetition counts exact raw text across all generated chunks, before filters. "
                "Source positions use reported integer spans; invalid spans sort last. "
                "Text ordering compares raw Unicode characters, including case and whitespace. "
                "Ties retain original chunk order; downloads use the selected order."
            ),
        )
        export_key = "chunk_explorer_prepared_export"
        prepared = st.session_state.get(export_key)
        if prepared and (
            "text_data" not in prepared
            or "jsonl_data" not in prepared
            or prepared["generation"] != state_key or prepared["query"] != query
            or prepared.get("min_characters") != min_characters
            or prepared.get("max_characters") != max_characters
            or prepared.get("repeated_text_only", False) != repeated_text_only
            or prepared.get("sort_order", "Original order") != sort_order
            or prepared.get("excluded_element_types", []) != excluded_element_types
            or prepared.get("excluded_sections", []) != excluded_sections
            or prepared.get("element_types", []) != element_types
            or prepared.get("sections", []) != sections
            or prepared.get("pages", []) != pages
            or prepared.get("unique_text_only", False) != unique_text_only
            or prepared.get("excluded_text", "") != excluded_text
            or prepared.get("min_chunk_number", 1) != min_chunk_number
            or prepared.get("max_chunk_number") != max_chunk_number
            or prepared.get("min_words", 0) != min_words
            or prepared.get("max_words") != max_words
            or prepared.get("whole_words", False) != whole_words
            or prepared.get("any_search_terms", False) != any_search_terms
            or prepared.get("all_search_terms", False) != all_search_terms
            or prepared.get("case_sensitive", False) != case_sensitive
            or prepared.get("min_occurrences", 1) != min_occurrences
            or prepared.get("max_occurrences") != max_occurrences
            or prepared.get("min_source_start") != min_source_start
            or prepared.get("max_source_end") != max_source_end
            or prepared.get("min_source_end") != min_source_end
            or prepared.get("max_source_start") != max_source_start
            or prepared.get("min_lines", 0) != min_lines
            or prepared.get("max_lines") != max_lines
        ):
            st.session_state.pop(export_key)
            prepared = None
        if (min_source_end is not None and max_source_end is not None
                and min_source_end > max_source_end):
            st.error("Minimum source end must not exceed maximum source end.")
            return
        if (min_source_start is not None and max_source_start is not None
                and min_source_start > max_source_start):
            st.error("Minimum source start must not exceed maximum source start.")
            return
        if max_occurrences is not None and min_occurrences > max_occurrences:
            st.error("Minimum occurrences must not exceed maximum occurrences.")
            return
        if max_lines is not None and min_lines > max_lines:
            st.error("Minimum lines must not exceed maximum lines.")
            return
        if max_words is not None and min_words > max_words:
            st.error("Minimum words must not exceed maximum words.")
            return
        if max_characters is not None and min_characters > max_characters:
            st.error("Minimum characters must not exceed maximum characters.")
            return
        if max_chunk_number is not None and min_chunk_number > max_chunk_number:
            st.error("First chunk number must not exceed last chunk number.")
            return
        indices = matching_chunk_indices(
            chunks, query, min_characters, max_characters, repeated_text_only, sort_order,
            element_types, sections, pages, unique_text_only, excluded_text,
            min_chunk_number, max_chunk_number, min_words, max_words, case_sensitive,
            min_lines, max_lines, all_search_terms, min_occurrences, max_occurrences,
            min_source_start, max_source_start, any_search_terms, whole_words,
            min_source_end, max_source_end, excluded_element_types, excluded_sections
        )
        st.caption(
            f"{len(indices)} of {len(chunks)} chunks match. Original chunk numbers are retained."
        )
        if not prepared and st.button(
            "Prepare JSON download",
            key=f"chunk_explorer_prepare_{state_key}",
            disabled=not indices,
        ):
            prepared = {
                "generation": state_key,
                "query": query,
                "min_characters": min_characters,
                "max_characters": max_characters,
                "repeated_text_only": repeated_text_only,
                "sort_order": sort_order,
                "excluded_element_types": excluded_element_types,
                "excluded_sections": excluded_sections,
                "element_types": element_types,
                "sections": sections,
                "pages": pages,
                "unique_text_only": unique_text_only,
                "excluded_text": excluded_text,
                "min_chunk_number": min_chunk_number,
                "max_chunk_number": max_chunk_number,
                "min_words": min_words,
                "max_words": max_words,
                "case_sensitive": case_sensitive,
                "all_search_terms": all_search_terms,
                "any_search_terms": any_search_terms,
                "whole_words": whole_words,
                "min_occurrences": min_occurrences,
                "max_occurrences": max_occurrences,
                "min_source_start": min_source_start,
                "max_source_start": max_source_start,
                "min_source_end": min_source_end,
                "max_source_end": max_source_end,
                "min_lines": min_lines,
                "max_lines": max_lines,
                "data": serialize_chunk_selection(
                    chunks, query, document_name, min_characters, max_characters,
                    repeated_text_only, sort_order, element_types, sections, pages,
                    unique_text_only, excluded_text, min_chunk_number, max_chunk_number,
                    min_words, max_words, case_sensitive, min_lines, max_lines, all_search_terms,
                    min_occurrences, max_occurrences, min_source_start, max_source_start,
                    any_search_terms, whole_words, min_source_end, max_source_end,
                    excluded_element_types, excluded_sections,
                ),
                "text_data": serialize_chunk_text(chunks, indices),
                "jsonl_data": serialize_chunk_jsonl(chunks, indices, document_name),
            }
            st.session_state[export_key] = prepared
        if prepared:
            st.download_button(
                "Download matching chunks as JSONL",
                data=prepared["jsonl_data"],
                file_name="chunks.jsonl",
                mime="application/x-ndjson",
                key=f"chunk_explorer_jsonl_download_{state_key}",
                help="One JSON record per matching chunk, with raw text and original offsets.",
            )
            st.download_button(
                "Download matching chunks as text",
                data=prepared["text_data"],
                file_name="chunks.txt",
                mime="text/plain; charset=utf-8",
                key=f"chunk_explorer_text_download_{state_key}",
                help="Download full raw text in the selected order with original chunk numbers.",
            )
            st.download_button(
                "Download matching chunks",
                data=prepared["data"],
                file_name="chunks.json",
                mime="application/json",
                key=f"chunk_explorer_download_{state_key}",
                help="Export full raw text, original chunk numbers, and source offsets as JSON.",
            )
        if not indices:
            st.info("No matching chunks. Clear or change the filters to inspect other chunks.")
            return

        selection = json.dumps([
            query, min_characters, max_characters, repeated_text_only, sort_order,
            element_types, sections, pages, unique_text_only, excluded_text,
            min_chunk_number, max_chunk_number, min_words, max_words, case_sensitive,
            min_lines, max_lines, all_search_terms, min_occurrences, max_occurrences,
            min_source_start, max_source_start, any_search_terms, whole_words,
            min_source_end, max_source_end, excluded_element_types, excluded_sections
        ])
        query_key = hashlib.sha256(selection.encode("utf-8")).hexdigest()[:16]
        selected = st.selectbox(
            "Inspect chunk",
            options=indices,
            format_func=lambda index: f"Chunk {index + 1} · {len(chunks[index].text):,} characters",
            key=f"chunk_explorer_selection_{state_key}_{query_key}",
        )
        neighbors = st.number_input(
            "Neighboring chunks on each side", min_value=0, max_value=3, value=0, step=1,
            key=f"chunk_explorer_neighbors_{state_key}",
            help=(
                "Inspect up to three chunks on each side in original document order, "
                "even when filters hide them. Set zero to show only the selected chunk."
            ),
        )
        if neighbors:
            st.caption(
                "Neighbor preview uses original chunk order and includes chunks outside "
                "the filters. Downloads still include matching chunks only."
            )
        for index in range(
            max(0, selected - neighbors), min(len(chunks), selected + neighbors + 1)
        ):
            chunk = chunks[index]
            if neighbors:
                relation = "Selected chunk" if index == selected else (
                    "Before selected chunk" if index < selected else "After selected chunk"
                )
                st.caption(f"Chunk {index + 1} · {relation}")
            st.caption(f"Source offsets: {chunk.start_index}–{chunk.end_index}")
            st.code(chunk.text, language=None)
            if index == selected:
                st.json(chunk.metadata, expanded=False)

        if source_text is not None and st.checkbox(
            "Compare selected chunk with source text",
            key=f"chunk_explorer_source_{state_key}",
            help="Inspect the parsed source at the selected chunk's reported character offsets.",
        ):
            render_chunk_source_alignment(chunks[selected], selected + 1, source_text, state_key)


def render_chunk_source_alignment(
    chunk: Any, chunk_number: int, source_text: str, state_key: str,
) -> None:
    start, end = chunk.start_index, chunk.end_index
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(source_text):
        st.warning("Reported offsets are outside the parsed source or are not valid integers.")
        return
    source_slice = source_text[start:end]
    st.caption(
        f"Parsed source slice for chunk {chunk_number}: [{start}, {end}) · "
        "zero-based character offsets, end excluded. Offsets are used as reported; "
        "the chunker may normalize text or report approximate positions."
    )
    st.code(source_slice, language=None)
    context = st.number_input(
        "Source context characters on each side", min_value=0, max_value=1000, value=0, step=1,
        key=f"chunk_explorer_source_context_{state_key}",
        help=(
            "Show up to 1,000 raw characters before and after the reported slice. "
            "Zero hides context."
        ),
    )
    if context:
        before_start = max(0, start - context)
        after_end = min(len(source_text), end + context)
        st.caption(f"Source before chunk {chunk_number}: [{before_start}, {start})")
        st.code(source_text[before_start:start], language=None)
        st.caption(f"Source after chunk {chunk_number}: [{end}, {after_end})")
        st.code(source_text[end:after_end], language=None)
    if source_slice == chunk.text:
        st.info("Chunk text matches the reported source slice exactly.")
        return
    st.info("Chunk text differs from the reported source slice.")
    if st.checkbox("Show source line differences", key=f"chunk_explorer_source_diff_{state_key}"):
        difference = "\n".join(unified_diff(
            source_slice.split("\n"), chunk.text.split("\n"),
            fromfile="Reported source slice", tofile=f"Chunk {chunk_number}", lineterm="",
        ))
        st.code(difference, language="diff")
