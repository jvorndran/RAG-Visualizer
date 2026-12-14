import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_line_bounds_follow_splitlines_and_preserve_original_chunks():
    texts = ["", " ", "a\n", "a\nb", "a\r\nb", "a\rb", "a\u2028b", "\n\n", "a\nb"]
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i + len(t), metadata={})
              for i, t in enumerate(texts)]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, "", max_lines=0) == [0]
    assert matching_chunk_indices(chunks, "", min_lines=1, max_lines=1) == [1, 2]
    assert matching_chunk_indices(chunks, "", min_lines=2, max_lines=2) == list(range(3, 9))
    assert matching_chunk_indices(chunks, "a", min_lines=2, repeated_text_only=True,
                                  unique_text_only=True, min_words=2,
                                  sort_order="Longest first") == [3]
    assert matching_chunk_indices(chunks, "", min_lines=3) == []
    assert matching_chunk_indices([], "", min_lines=1) == []
    payload = json.loads(serialize_chunk_selection(
        chunks, "", "doc.txt", min_lines=2, max_lines=2, min_chunk_number=4,
        max_chunk_number=5, sort_order="Longest first",
    ))
    assert payload["min_lines"] == 2 and payload["max_lines"] == 2
    assert payload["chunks"] == [
        {"chunk_number": i + 1, "text": texts[i], "start_index": i,
         "end_index": i + len(texts[i])} for i in [4, 3]
    ]
    defaults = json.loads(serialize_chunk_selection(chunks, "", None))
    assert defaults["min_lines"] == 0 and defaults["max_lines"] is None
    assert chunks == before


def test_line_controls_invalidate_downloads_reject_reversed_bounds_and_reset():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(["", "one", "two\\nlines", "three\\ntext\\nlines"])]
render_chunk_explorer(chunks, st.session_state.get("generation", "first"))
'''
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        assert not app.exception
        app.button[0].click().run()
        calls = download.call_count
        app.number_input(key="chunk_explorer_min_lines_first").set_value(2).run()
        assert download.call_count == calls
        assert "chunk_explorer_prepared_export" not in app.session_state
        assert app.selectbox[0].value == 2
        app.button[0].click().run()
        payload = json.loads(download.call_args.kwargs["data"])
        assert payload["min_lines"] == 2 and payload["max_lines"] is None
        calls = download.call_count
        app.number_input(key="chunk_explorer_max_lines_first").set_value(1).run()
        assert download.call_count == calls
        assert app.error[0].value == "Minimum lines must not exceed maximum lines."
        assert not app.selectbox and not app.button
        app.number_input(key="chunk_explorer_max_lines_first").set_value(2).run()
        assert app.selectbox[0].value == 2
        app.button[0].click().run()
        payload = json.loads(download.call_args.kwargs["data"])
        assert payload["max_lines"] == 2
        assert [row["chunk_number"] for row in payload["chunks"]] == [3]
        app.number_input(key="chunk_explorer_min_lines_first").set_value(0).run()
        app.number_input(key="chunk_explorer_max_lines_first").set_value(0).run()
        assert app.selectbox[0].value == 0
        app.session_state["generation"] = "next"
        app.run()
        assert app.number_input(key="chunk_explorer_min_lines_next").value == 0
        assert app.number_input(key="chunk_explorer_max_lines_next").value is None
        assert "chunk_explorer_prepared_export" not in app.session_state
        assert len(app.selectbox[0].options) == 4
        assert not app.exception
