"""Repeat inspection uses the complete generated set and refreshes safely."""

from streamlit.testing.v1 import AppTest

SCRIPT = '''
import streamlit as st
from unravel.services.chunking import Chunk
from unravel.ui.components.chunk_diagnostics import render_chunk_diagnostics
mode = st.selectbox("Data", ["Original", "Replacement", "Unique", "Empty"])
texts = {"Original": ["Café\\n", "", "Café\\n", "", "tail"],
         "Replacement": ["new", "new"], "Unique": ["one"], "Empty": []}[mode]
render_chunk_diagnostics([Chunk(text, -1, -1, {}) for text in texts])
'''
SHOW = "chunk_diagnostics_repeats"
GROUP = "chunk_diagnostics_repeat_group"


def test_repeat_inspector_is_optional_and_independent_of_character_threshold():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    assert not app.checkbox(key=SHOW).value
    app.selectbox(key="chunk_diagnostics_size").select("At least").run()
    app.number_input(key="chunk_diagnostics_threshold").set_value(999).run()
    app.checkbox(key=SHOW).check().run()
    assert app.dataframe[0].value["copies"].tolist() == [2, 2]
    assert app.code[0].value == "Café"
    app.selectbox(key=GROUP).select(1).run()
    assert app.code[0].value == ""
    assert any("2, 4" in c.value for c in app.caption)
    app.checkbox(key=SHOW).uncheck().run()
    assert not any(s.key == GROUP for s in app.selectbox)
    assert not app.exception


def test_repeat_selection_recovers_after_replacement_and_unique_sets():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    app.checkbox(key=SHOW).check().run()
    app.selectbox(key=GROUP).select(1).run()
    app.selectbox[0].select("Replacement").run()
    assert app.selectbox(key=GROUP).value == 0
    assert app.code[0].value == "new"
    app.selectbox[0].select("Unique").run()
    assert any("No exact repeat groups" in i.value for i in app.info)
    assert not any(s.key == GROUP for s in app.selectbox)
    app.selectbox[0].select("Empty").run()
    assert not app.checkbox
    assert not app.exception
