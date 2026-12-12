"""Size diagnostics and a raw-text inspector for generated chunks."""

from collections.abc import Sequence
from difflib import unified_diff
from statistics import median

import streamlit as st

from unravel.services.chunk_diagnostics import (
    get_chunk_boundary_overlaps,
    get_chunk_repeat_groups,
    get_chunk_size_distribution,
    get_chunk_size_rows,
    serialize_chunk_size_rows,
)
from unravel.services.chunking import Chunk


def render_chunk_diagnostics(chunks: Sequence[Chunk]) -> None:
    with st.expander("Chunk diagnostics", expanded=False):
        if not chunks:
            st.info("No chunks to inspect.")
            return

        rows = get_chunk_size_rows(chunks)
        sizes = [row["characters"] for row in rows]
        count, middle, largest, duplicates = st.columns(4)
        count.metric("Chunks", len(rows))
        middle.metric("Median characters", f"{median(sizes):g}")
        largest.metric("Largest chunk", max(sizes))
        duplicates.metric("Exact repeats", sum(row["duplicate_of"] is not None for row in rows))
        st.caption(
            f"{sizes.count(0)} empty chunks. Character counts include whitespace and HTML markup; "
            "they are not token counts. Repeats match raw text exactly, including empty text. "
            "Source indexes are the positions reported by the chunker."
        )

        if st.checkbox("Show size distribution", key="chunk_diagnostics_distribution"):
            buckets = st.selectbox(
                "Maximum size buckets", [5, 10, 20], index=1,
                key="chunk_diagnostics_bins",
            )
            st.caption(
                "All generated chunks, including empty chunks, grouped by raw character count. "
                "Ranges are inclusive and equally wide, starting at zero. Empty ranges remain "
                "visible; fewer buckets are used when sizes are small. Character thresholds "
                "below do not filter this chart."
            )
            st.vega_lite_chart(get_chunk_size_distribution(chunks, buckets), {
                "mark": "bar",
                "encoding": {
                    "x": {"field": "range", "type": "ordinal", "sort": None,
                          "title": "Raw characters (inclusive)"},
                    "y": {"field": "chunks", "type": "quantitative", "title": "Chunks",
                          "axis": {"tickMinStep": 1}},
                    "tooltip": [{"field": "range", "title": "Characters"},
                                {"field": "chunks", "title": "Chunks"}],
                },
            })

        if st.checkbox("Inspect adjacent chunk overlap", key="chunk_diagnostics_boundaries"):
            render_chunk_boundary_overlaps(chunks)

        if st.checkbox("Inspect exact repeat groups", key="chunk_diagnostics_repeats"):
            render_chunk_repeat_groups(chunks)

        mode = st.selectbox(
            "Inspect by character count",
            ["All", "At least", "At most"],
            key="chunk_diagnostics_size",
        )
        visible_rows = rows
        minimum = maximum = None
        if mode != "All":
            threshold = st.number_input(
                "Character threshold", min_value=0, value=100, step=1,
                key="chunk_diagnostics_threshold",
            )
            if mode == "At least":
                minimum = threshold
            else:
                maximum = threshold
            visible_rows = [
                row for row in rows
                if (row["characters"] >= threshold if mode == "At least"
                    else row["characters"] <= threshold)
            ]

        st.download_button(
            "Download visible diagnostics as JSON",
            data=serialize_chunk_size_rows(visible_rows, len(rows), minimum, maximum),
            file_name="chunk-diagnostics.json",
            mime="application/json",
            key="chunk_diagnostics_download",
        )

        if not visible_rows:
            st.info("No chunks match this character threshold.")
            return

        st.dataframe(visible_rows, hide_index=True)
        indices = [row["chunk"] - 1 for row in visible_rows]
        selection_key = "chunk_diagnostics_chunk"
        if st.session_state.get(selection_key) not in indices:
            st.session_state[selection_key] = indices[0]
        index = st.selectbox(
            "Inspect a chunk",
            indices,
            format_func=lambda i: f"Chunk {i + 1} · {sizes[i]} characters",
            key=selection_key,
        )
        compare = st.checkbox(
            "Compare with another chunk", key="chunk_diagnostics_compare",
            help="Inspect any other generated chunk beside the selected chunk.",
        )
        if not compare or len(chunks) < 2:
            st.code(chunks[index].text, language=None)
            st.json(chunks[index].metadata, expanded=False)
            if compare:
                st.info("Generate another chunk to compare text.")
            return

        choices = [i for i in range(len(chunks)) if i != index]
        comparison_key = "chunk_diagnostics_comparison_chunk"
        if st.session_state.get(comparison_key) not in choices:
            st.session_state[comparison_key] = choices[0]
        other = st.selectbox(
            "Compare with chunk", choices,
            format_func=lambda i: f"Chunk {i + 1} · {sizes[i]} characters",
            key=comparison_key,
            help="Choose from the complete generated set, including chunks outside the threshold.",
        )
        for column, position in zip(st.columns(2), (index, other)):
            with column:
                st.caption(f"Chunk {position + 1} · {sizes[position]} characters")
                st.code(chunks[position].text, language=None)
                st.json(chunks[position].metadata, expanded=False)

        if st.checkbox("Show line differences", key="chunk_diagnostics_diff"):
            if chunks[index].text == chunks[other].text:
                st.info("The raw chunk texts are identical.")
            else:
                difference = "\n".join(unified_diff(
                    chunks[index].text.split("\n"), chunks[other].text.split("\n"),
                    fromfile=f"Chunk {index + 1}", tofile=f"Chunk {other + 1}", lineterm="",
                ))
                st.code(difference, language="diff")


def render_chunk_repeat_groups(chunks: Sequence[Chunk]) -> None:
    groups = get_chunk_repeat_groups(chunks)
    st.caption(
        "Exact full-text repeats across all generated chunks, in first-occurrence order. "
        "Case, whitespace and Unicode form are preserved; empty text can repeat. "
        "Character thresholds below do not filter these groups."
    )
    if not groups:
        st.info("No exact repeat groups in the generated chunks.")
        return
    st.dataframe(groups, hide_index=True)
    choices = list(range(len(groups)))
    key = "chunk_diagnostics_repeat_group"
    if st.session_state.get(key) not in choices:
        st.session_state[key] = choices[0]
    selected = st.selectbox(
        "Inspect a repeat group", choices, key=key,
        format_func=lambda i: (
            f"First chunk {groups[i]['first_chunk']} · {groups[i]['copies']} copies"
        ),
    )
    group = groups[selected]
    st.caption("Original chunk numbers: " + ", ".join(map(str, group["chunks"])))
    st.code(chunks[group["first_chunk"] - 1].text, language=None)


def render_chunk_boundary_overlaps(chunks: Sequence[Chunk]) -> None:
    rows = get_chunk_boundary_overlaps(chunks)
    st.caption(
        "Longest exact suffix/prefix match at each boundary in the complete generated order. "
        "Case, whitespace and Unicode form are preserved. Text matches do not prove shared "
        "source positions or measure the configured overlap."
    )
    if not rows:
        st.info("Generate at least two chunks to inspect adjacent boundaries.")
        return
    st.dataframe(rows, hide_index=True)
    key = "chunk_diagnostics_boundary_pair"
    choices = list(range(len(rows)))
    if st.session_state.get(key) not in choices:
        st.session_state[key] = choices[0]
    selected = st.selectbox(
        "Inspect a boundary", choices, key=key,
        format_func=lambda i: (
            f"Chunk {rows[i]['left_chunk']} to {rows[i]['right_chunk']} · "
            f"{rows[i]['overlap_characters']} shared characters"
        ),
    )
    row = rows[selected]
    if row["overlap_characters"]:
        st.code(chunks[row["right_chunk"] - 1].text[:row["overlap_characters"]], language=None)
    else:
        st.info("No exact suffix/prefix overlap at this boundary.")
