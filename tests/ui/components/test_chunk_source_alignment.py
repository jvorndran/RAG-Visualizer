import json
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

SCRIPT = '''
from copy import deepcopy
from types import SimpleNamespace
import streamlit as st
from unravel.ui.components.chunk_explorer import render_chunk_explorer

source = "Prefix\\nStraße <tag>\\nTail\\n"
chunks = [
    SimpleNamespace(text="Straße <tag>", start_index=7, end_index=19, metadata={}),
    SimpleNamespace(text="Changed\\n", start_index=20, end_index=25, metadata={}),
]
before = deepcopy(chunks)
render_chunk_explorer(chunks, st.session_state.get("generation", "first"), source_text=source)
st.session_state["chunks_unchanged"] = chunks == before
'''


def test_source_preview_uses_exact_offsets_and_keeps_exports_and_chunks():
    with patch("unravel.ui.components.chunk_explorer.st.download_button"):
        app = AppTest.from_string(SCRIPT).run(timeout=30)
        assert not app.exception
        assert [code.value for code in app.code] == ["Straße <tag>"]
        app.button[0].click().run()
        prepared = dict(app.session_state["chunk_explorer_prepared_export"])
        app.checkbox(key="chunk_explorer_source_first").check().run()
        assert [code.value for code in app.code] == ["Straße <tag>", "Straße <tag>"]
        assert any("matches the reported source slice exactly" in item.value for item in app.info)
        assert app.session_state["chunk_explorer_prepared_export"] == prepared
        assert json.loads(prepared["data"])["count"] == 2
        assert app.session_state["chunks_unchanged"]
        assert not app.exception


def test_source_difference_follows_selection_and_resets_with_generation():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    app.selectbox[0].select(1).run()
    app.checkbox(key="chunk_explorer_source_first").check().run()
    assert [code.value for code in app.code] == ["Changed", "Tail"]
    app.checkbox(key="chunk_explorer_source_diff_first").check().run()
    difference = app.code[-1].value
    assert "--- Reported source slice" in difference and "+++ Chunk 2" in difference
    assert "-Tail" in difference and "+Changed" in difference
    assert app.session_state["chunks_unchanged"]
    app.session_state["generation"] = "next"
    app.run()
    assert not app.checkbox(key="chunk_explorer_source_next").value
    assert [code.value for code in app.code] == ["Straße <tag>"]
    assert not app.exception


@pytest.mark.parametrize("start,end", [(-1, 4), (5, 4), (0, 99), (True, 4), (0, 1.5)])
def test_invalid_reported_offsets_are_not_silently_clipped(start, end):
    script = SCRIPT.replace(
        "start_index=7, end_index=19", f"start_index={start!r}, end_index={end!r}"
    )
    app = AppTest.from_string(script).run(timeout=30)
    app.checkbox(key="chunk_explorer_source_first").check().run()
    assert any("outside the parsed source or are not valid integers" in item.value
               for item in app.warning)
    assert [code.value for code in app.code] == ["Straße <tag>"]
    assert not app.exception


def test_empty_source_and_absent_source_have_distinct_behavior():
    script = SCRIPT.replace('source = "Prefix\\nStraße <tag>\\nTail\\n"', 'source = ""')
    script = script.replace('text="Straße <tag>", start_index=7, end_index=19',
                            'text="", start_index=0, end_index=0')
    app = AppTest.from_string(script).run(timeout=30)
    app.checkbox(key="chunk_explorer_source_first").check().run()
    assert [code.value for code in app.code] == ["", ""]
    assert not app.exception
    app = AppTest.from_string(SCRIPT.replace(", source_text=source", "")).run(timeout=30)
    assert not any(item.label == "Compare selected chunk with source text" for item in app.checkbox)
    assert not app.exception
