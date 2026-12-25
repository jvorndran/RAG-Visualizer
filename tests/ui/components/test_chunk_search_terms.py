import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_all_terms_search_is_literal_order_independent_and_composes():
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i + len(t), metadata={})
              for i, t in enumerate(["alpha beta", "BETA\nalpha", "alphabet", "alpha beta",
                                     "Straße [x]", "[x] STRASSE", ""])]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, "alpha beta") == [0, 3]
    assert matching_chunk_indices(chunks, " beta\talpha ", all_search_terms=True) == [0, 1, 3]
    assert matching_chunk_indices(chunks, "alpha alpha", all_search_terms=True) == [0, 1, 2, 3]
    assert matching_chunk_indices(chunks, "STRASSE [x]", all_search_terms=True) == [4, 5]
    assert matching_chunk_indices(chunks, "STRASSE [x]", all_search_terms=True,
                                  case_sensitive=True) == [5]
    assert matching_chunk_indices(chunks, ".* alpha", all_search_terms=True) == []
    assert matching_chunk_indices(chunks, "alpha beta", all_search_terms=True,
                                  excluded_text="beta", case_sensitive=True) == []
    assert matching_chunk_indices(chunks, "alpha beta", all_search_terms=True,
                                  repeated_text_only=True, unique_text_only=True,
                                  min_lines=1, max_lines=1, min_chunk_number=2) == [3]
    assert matching_chunk_indices(chunks, " \t ", all_search_terms=True) == list(range(7))
    assert matching_chunk_indices([], "alpha beta", all_search_terms=True) == []
    output = json.loads(serialize_chunk_selection(
        chunks, "beta alpha", "doc", all_search_terms=True, sort_order="Longest first",
    ))
    assert output["all_search_terms"] is True
    assert [r["chunk_number"] for r in output["chunks"]] == [1, 2, 4]
    assert output["chunks"][1]["text"] == "BETA\nalpha"
    assert output["chunks"][1]["start_index"] == 1
    assert json.loads(serialize_chunk_selection(chunks, "", None))["all_search_terms"] is False
    assert chunks == before


def test_terms_control_invalidates_downloads_and_resets_with_generation():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(["alpha beta", "beta alpha", "alpha"])]
render_chunk_explorer(chunks, st.session_state.get("generation", "first"))
'''
    key = "chunk_explorer_search_mode_first"
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        assert app.radio(key=key).value == "Literal phrase"
        app.text_input[0].set_value("alpha beta").run()
        assert len(app.selectbox[0].options) == 1
        app.button[0].click().run()
        calls = download.call_count
        app.radio(key=key).set_value("All terms").run()
        assert download.call_count == calls
        assert len(app.selectbox[0].options) == 2
        assert "chunk_explorer_prepared_export" not in app.session_state
        app.button[0].click().run()
        payload = json.loads(download.call_args.kwargs["data"])
        assert payload["all_search_terms"] is True
        assert [r["chunk_number"] for r in payload["chunks"]] == [1, 2]
        app.radio(key=key).set_value("Literal phrase").run()
        assert "chunk_explorer_prepared_export" not in app.session_state
        app.radio(key=key).set_value("All terms").run()
        app.session_state["generation"] = "next"
        app.run()
        assert app.radio(key="chunk_explorer_search_mode_next").value == "Literal phrase"
        assert not app.exception
