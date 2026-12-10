"""Inspect boundary matches across the complete generated chunk sequence."""

from streamlit.testing.v1 import AppTest

SCRIPT = '''
import streamlit as st
from unravel.services.chunking import Chunk
from unravel.ui.components.chunk_diagnostics import render_chunk_diagnostics

texts = ["prefix Café\\n ", "Café\\n rest", "rest", "", "end"]
if st.button("Replace"):
    st.session_state["replacement"] = True
if st.session_state.get("replacement"):
    texts = texts[:2]
chunks = [Chunk(text, -1, -1, {}) for text in texts]
render_chunk_diagnostics(chunks)
'''

SHOW = "chunk_diagnostics_boundaries"
PAIR = "chunk_diagnostics_boundary_pair"


def test_boundary_inspector_is_opt_in_and_keeps_raw_matches_outside_size_filter():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    assert not app.checkbox(key=SHOW).value
    assert not any(s.key == PAIR for s in app.selectbox)
    app.selectbox(key="chunk_diagnostics_size").select("At least").run()
    app.number_input(key="chunk_diagnostics_threshold").set_value(999).run()
    app.checkbox(key=SHOW).check().run()
    assert app.dataframe[0].value.to_dict("records") == [
        {"left_chunk": 1, "right_chunk": 2, "overlap_characters": 6},
        {"left_chunk": 2, "right_chunk": 3, "overlap_characters": 4},
        {"left_chunk": 3, "right_chunk": 4, "overlap_characters": 0},
        {"left_chunk": 4, "right_chunk": 5, "overlap_characters": 0},
    ]
    assert app.code[0].value == "Café\n "
    app.selectbox(key=PAIR).select(1).run()
    assert app.code[0].value == "rest"
    app.selectbox(key=PAIR).select(2).run()
    assert any("No exact suffix/prefix overlap" in i.value for i in app.info)
    assert not app.code
    app.checkbox(key=SHOW).uncheck().run()
    assert not app.dataframe
    assert not app.exception


def test_boundary_selection_recovers_when_generated_set_changes():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    app.checkbox(key=SHOW).check().run()
    app.selectbox(key=PAIR).select(3).run()
    app.button[0].click().run()
    assert app.selectbox(key=PAIR).value == 0
    assert app.code[0].value == "Café\n "
    assert not app.exception


def test_single_and_empty_sets_have_no_boundary_selection():
    single = AppTest.from_string(SCRIPT.replace("for text in texts]", "for text in texts[:1]]"))
    single.run(timeout=30).checkbox(key=SHOW).check().run()
    assert any("at least two chunks" in i.value for i in single.info)
    assert not any(s.key == PAIR for s in single.selectbox)
    assert not single.exception
    empty = AppTest.from_string(SCRIPT.replace("for text in texts]", "for text in []]"))
    empty.run(timeout=30)
    assert not empty.checkbox
    assert not empty.exception
