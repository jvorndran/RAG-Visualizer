from unittest.mock import patch

from streamlit.testing.v1 import AppTest

SCRIPT = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
source = "01234Straße67890"
chunks = [SimpleNamespace(text="Straße", start_index=5, end_index=11, metadata={}),
          SimpleNamespace(text="", start_index=0, end_index=0, metadata={}),
          SimpleNamespace(text="", start_index=len(source), end_index=len(source), metadata={})]
render_chunk_explorer(chunks, st.session_state.get("generation", "first"), source_text=source)
'''


def test_source_context_is_bounded_and_preserves_exports_and_selection():
    with patch("unravel.ui.components.chunk_explorer.st.download_button"):
        app = AppTest.from_string(SCRIPT).run(timeout=30)
        app.button[0].click().run()
        prepared = dict(app.session_state["chunk_explorer_prepared_export"])
        app.checkbox(key="chunk_explorer_source_first").check().run()
        control = app.number_input(key="chunk_explorer_source_context_first")
        assert control.value == 0
        control.set_value(3).run()
        assert [c.value for c in app.code] == ["Straße", "Straße", "234", "678"]
        assert app.session_state["chunk_explorer_prepared_export"] == prepared
        assert app.selectbox[0].value == 0
        assert any("[2, 5)" in c.value for c in app.caption)
        assert any("[11, 14)" in c.value for c in app.caption)
        assert not app.exception


def test_source_context_clips_only_context_and_tracks_selected_offsets():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    app.checkbox(key="chunk_explorer_source_first").check().run()
    app.number_input(key="chunk_explorer_source_context_first").set_value(1000).run()
    assert [c.value for c in app.code][-2:] == ["01234", "67890"]
    app.selectbox[0].select(1).run()
    assert [c.value for c in app.code] == ["", "", "", "01234Straße67890"]
    app.selectbox[0].select(2).run()
    assert [c.value for c in app.code] == ["", "", "01234Straße67890", ""]
    app.session_state["generation"] = "next"
    app.run()
    app.checkbox(key="chunk_explorer_source_next").check().run()
    assert app.number_input(key="chunk_explorer_source_context_next").value == 0
    assert not app.exception
