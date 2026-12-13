import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_case_sensitive_search_and_exclusion_preserve_raw_text_and_identity():
    chunks = [SimpleNamespace(text=text, start_index=i, end_index=i + len(text), metadata={})
              for i, text in enumerate(["Straße", "STRASSE", "Straße", "[Raw]", "raw", ""])]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, " STRASSE ") == [0, 1, 2]
    assert matching_chunk_indices(chunks, " STRASSE ", case_sensitive=True) == [1]
    assert matching_chunk_indices(chunks, "[Raw]", case_sensitive=True) == [3]
    assert matching_chunk_indices(chunks, "[raw]", case_sensitive=True) == []
    assert matching_chunk_indices(
        chunks, "", excluded_text="raw", case_sensitive=True,
    ) == [0, 1, 2, 3, 5]
    assert matching_chunk_indices(chunks, "Straße", repeated_text_only=True,
                                  unique_text_only=True, min_words=1,
                                  case_sensitive=True) == [0]
    output = json.loads(serialize_chunk_selection(
        chunks, "STRASSE", "doc.txt", case_sensitive=True,
    ))
    assert output["case_sensitive"] is True
    assert [row["chunk_number"] for row in output["chunks"]] == [2]
    assert output["chunks"][0]["text"] == "STRASSE"
    assert json.loads(serialize_chunk_selection(chunks, "", None))["case_sensitive"] is False
    assert matching_chunk_indices([], "x", case_sensitive=True) == []
    assert chunks == before


def test_case_control_invalidates_both_downloads_and_resets_for_new_generation():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(["Needle", "needle", "Needle skip", "Needle SKIP"])]
render_chunk_explorer(chunks, st.session_state.get("generation", "first"))
'''
    key = "chunk_explorer_case_sensitive_first"
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        assert not app.checkbox(key=key).value
        app.text_input[0].set_value("Needle").run()
        app.text_input[1].set_value("skip").run()
        assert app.selectbox[0].options == ["Chunk 1 · 6 characters", "Chunk 2 · 6 characters"]
        app.button[0].click().run()
        calls = download.call_count
        app.checkbox(key=key).check().run()
        assert download.call_count == calls
        assert app.selectbox[0].value == 0
        assert len(app.selectbox[0].options) == 2
        app.button[0].click().run()
        payload = json.loads(download.call_args.kwargs["data"])
        assert payload["case_sensitive"] is True
        assert [row["chunk_number"] for row in payload["chunks"]] == [1, 4]
        app.checkbox(key=key).uncheck().run()
        assert "chunk_explorer_prepared_export" not in app.session_state
        app.checkbox(key=key).check().run()
        app.session_state["generation"] = "next"
        app.run()
        assert not app.checkbox(key="chunk_explorer_case_sensitive_next").value
        assert not app.exception
