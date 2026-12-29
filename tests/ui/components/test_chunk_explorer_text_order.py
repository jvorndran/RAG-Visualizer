import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_raw_text_sort_uses_unicode_order_with_stable_ties_and_filter_composition():
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
              for i, t in enumerate(["b", "A", "a", "", "é", "a", " a", "a\n"])]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, "", sort_order="Text ascending") == [
        3, 6, 1, 2, 5, 7, 0, 4,
    ]
    assert matching_chunk_indices(chunks, "", sort_order="Text descending") == [
        4, 0, 7, 2, 5, 1, 6, 3,
    ]
    assert matching_chunk_indices(chunks, "a", sort_order="Text descending", case_sensitive=True,
                                  unique_text_only=True, max_characters=2) == [7, 2, 6]
    payload = json.loads(serialize_chunk_selection(chunks, "a", None, sort_order="Text descending"))
    assert payload["sort_order"] == "Text descending"
    assert [row["chunk_number"] for row in payload["chunks"]] == [8, 3, 6, 2, 7]
    assert matching_chunk_indices([], "", sort_order="Text ascending") == []
    assert chunks == before


def test_text_order_updates_inspector_downloads_and_resets_on_generation():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(["z", "a", "a"])]
render_chunk_explorer(chunks, st.session_state.get("generation", "first"))
'''
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        calls = download.call_count
        app.radio(key="chunk_explorer_sort_first").set_value("Text ascending").run()
        assert app.selectbox[0].value == 1
        assert download.call_count == calls
        app.button[0].click().run()
        payload = json.loads(download.call_args.kwargs["data"])
        assert [row["chunk_number"] for row in payload["chunks"]] == [2, 3, 1]
        prepared = app.session_state["chunk_explorer_prepared_export"]
        assert [json.loads(line)["chunk_number"]
                for line in prepared["jsonl_data"].splitlines()] == [2, 3, 1]
        assert prepared["text_data"].startswith("Chunk 2\n\na")
        app.session_state["generation"] = "next"
        app.run()
        assert app.radio(key="chunk_explorer_sort_next").value == "Original order"
        assert "chunk_explorer_prepared_export" not in app.session_state
        assert not app.exception
