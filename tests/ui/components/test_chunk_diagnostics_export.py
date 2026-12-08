"""Export the displayed diagnostic rows without exposing raw chunk text."""

import json
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.ui.components.test_chunk_diagnostics import SCRIPT
from unravel.services.chunk_diagnostics import serialize_chunk_size_rows


def test_diagnostic_json_keeps_scope_filters_order_zero_and_missing_values():
    rows = [
        {"chunk": 3, "characters": 0, "words": 0, "duplicate_of": 1,
         "start_index": -1, "end_index": -1},
        {"chunk": 1, "characters": 5, "words": 1, "duplicate_of": None,
         "start_index": 0, "end_index": 5},
    ]
    exported = serialize_chunk_size_rows(rows, 4, maximum_characters=5)
    assert json.loads(exported) == {
        "schema_version": 1, "scope": "visible_chunk_diagnostics", "total_chunks": 4,
        "filters": {"minimum_characters": None, "maximum_characters": 5},
        "count": 2, "chunks": rows,
    }
    empty = json.loads(serialize_chunk_size_rows([], 0))
    assert empty["chunks"] == [] and empty["count"] == empty["total_chunks"] == 0
    assert empty["filters"] == {"minimum_characters": None, "maximum_characters": None}
    assert exported.endswith("\n")


def test_download_tracks_thresholds_and_retains_original_duplicate_references():
    with patch("unravel.ui.components.chunk_diagnostics.st.download_button") as download:
        app = AppTest.from_string(SCRIPT).run(timeout=30)
        assert not app.exception
        assert download.call_args.kwargs["mime"] == "application/json"
        assert download.call_args.kwargs["file_name"] == "chunk-diagnostics.json"
        initial = json.loads(download.call_args.kwargs["data"])
        assert initial["count"] == initial["total_chunks"] == 4
        assert initial["filters"] == {"minimum_characters": None, "maximum_characters": None}
        app.selectbox(key="chunk_diagnostics_size").select("At most").run()
        app.number_input(key="chunk_diagnostics_threshold").set_value(5).run()
        exported = json.loads(download.call_args.kwargs["data"])
        rows = exported["chunks"]
        assert [r["chunk"] for r in rows] == [1, 3, 4]
        assert rows[1]["duplicate_of"] == 1
        assert rows[2]["characters"] == 0
        assert exported["count"] == 3 and exported["total_chunks"] == 4
        assert exported["filters"] == {"minimum_characters": None, "maximum_characters": 5}
        app.selectbox(key="chunk_diagnostics_size").select("At least").run()
        app.number_input(key="chunk_diagnostics_threshold").set_value(13).run()
        exported = json.loads(download.call_args.kwargs["data"])
        assert exported["chunks"] == [] and exported["count"] == 0
        assert exported["total_chunks"] == 4
        assert exported["filters"] == {"minimum_characters": 13, "maximum_characters": None}
        app.selectbox(key="chunk_diagnostics_size").select("All").run()
        assert json.loads(download.call_args.kwargs["data"]) == initial
        app.selectbox(key="chunk_diagnostics_size").select("At most").run()
        app.number_input(key="chunk_diagnostics_threshold").set_value(0).run()
        exported = json.loads(download.call_args.kwargs["data"])
        assert exported["filters"] == {"minimum_characters": None, "maximum_characters": 0}
        assert [r["chunk"] for r in exported["chunks"]] == [4]
        assert not app.exception


def test_download_refreshes_when_generated_chunks_change_and_empty_sets_are_safe():
    script = SCRIPT.replace("render_chunk_diagnostics(chunks)", """
import streamlit as st
if st.button("Replace"):
    st.session_state["replaced"] = True
if st.session_state.get("replaced"):
    chunks = [Chunk("秘密", -1, -1, {"secret": "metadata"})]
render_chunk_diagnostics(chunks)
""")
    with patch("unravel.ui.components.chunk_diagnostics.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        data = download.call_args.kwargs["data"]
        assert "秘密" not in data and "metadata" not in data
        assert json.loads(data)["chunks"] == [
            {"chunk": 1, "characters": 2, "words": 1, "duplicate_of": None,
             "start_index": -1, "end_index": -1},
        ]
        assert json.loads(data)["total_chunks"] == 1
        download.reset_mock()
        empty = AppTest.from_string(SCRIPT.replace("render_chunk_diagnostics(chunks)",
                                                 "render_chunk_diagnostics([])")).run(timeout=30)
        assert not empty.exception
        download.assert_not_called()
