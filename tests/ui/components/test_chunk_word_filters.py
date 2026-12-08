import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import (
    matching_chunk_indices,
    serialize_chunk_selection,
)


def test_word_bounds_count_whitespace_delimited_words_and_keep_original_identity():
    texts = ["", " \t\n", "one", "one\ttwo\nthree", "é\u2003two", "one", "a-b"]
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i + len(t))
              for i, t in enumerate(texts)]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, "", max_words=0) == [0, 1]
    assert matching_chunk_indices(chunks, "", min_words=2) == [3, 4]
    assert matching_chunk_indices(chunks, "", min_words=1, max_words=1) == [2, 5, 6]
    assert matching_chunk_indices(chunks, "one", min_words=1, max_words=2,
                                  repeated_text_only=True, unique_text_only=True) == [2]
    assert matching_chunk_indices(chunks, "", min_characters=4, min_words=1,
                                  sort_order="Longest first") == [3, 4]
    assert matching_chunk_indices([], "", max_words=0) == []
    output = json.loads(serialize_chunk_selection(chunks, "", "doc.txt", min_words=2))
    assert output["min_words"] == 2 and output["max_words"] is None
    assert [r["chunk_number"] for r in output["chunks"]] == [4, 5]
    assert output["chunks"][0]["text"] == texts[3]
    assert chunks == before


SCRIPT = '''
from types import SimpleNamespace
import streamlit as st
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i,t in enumerate(["", "one", "one two three"])]
render_chunk_explorer(chunks, st.session_state.get("generation", "first"))
'''


def test_word_controls_invalidate_both_downloads_reject_ranges_and_reset_generation():
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(SCRIPT).run(timeout=30)
        assert not app.exception
        app.button[0].click().run()
        calls = download.call_count
        app.number_input(key="chunk_explorer_min_words_first").set_value(2).run()
        assert not app.exception and download.call_count == calls
        assert app.selectbox[0].value == 2
        app.button[0].click().run()
        assert "Chunk 3" in download.call_args_list[-2].kwargs["data"]
        assert "Chunk 2" not in download.call_args_list[-2].kwargs["data"]
        payload = json.loads(download.call_args.kwargs["data"])
        assert payload["min_words"] == 2 and payload["count"] == 1
        app.number_input(key="chunk_explorer_max_words_first").set_value(1).run()
        assert app.error[0].value == "Minimum words must not exceed maximum words."
        assert not app.selectbox
        assert "chunk_explorer_prepared_export" not in app.session_state
        app.number_input(key="chunk_explorer_min_words_first").set_value(0).run()
        app.number_input(key="chunk_explorer_max_words_first").set_value(0).run()
        assert app.selectbox[0].value == 0
        app.number_input(key="chunk_explorer_min_words_first").set_value(4).run()
        app.number_input(key="chunk_explorer_max_words_first").set_value(None).run()
        assert not app.selectbox and app.button[0].disabled
        app.session_state["generation"] = "second"
        app.run()
        assert not app.exception
        assert app.number_input(key="chunk_explorer_min_words_second").value == 0
        assert app.number_input(key="chunk_explorer_max_words_second").value is None
        assert len(app.selectbox[0].options) == 3
