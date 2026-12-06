"""Compare arbitrary generated chunks without changing inspection filters."""
from streamlit.testing.v1 import AppTest

from tests.ui.components.test_chunk_diagnostics import SCRIPT

COMPARE = "chunk_diagnostics_compare"
SELECT = "chunk_diagnostics_comparison_chunk"
DIFF = "chunk_diagnostics_diff"


def test_comparison_uses_full_chunk_set_and_preserves_raw_text_and_metadata():
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    assert not app.checkbox(key=COMPARE).value
    app.selectbox(key="chunk_diagnostics_size").select("At most").run()
    app.number_input(key="chunk_diagnostics_threshold").set_value(5).run()
    app.checkbox(key=COMPARE).check().run()
    assert app.selectbox(key=SELECT).options == [
        "Chunk 2 · 12 characters", "Chunk 3 · 5 characters", "Chunk 4 · 0 characters",
    ]
    assert [c.value for c in app.code] == ["short", "longer chunk"]
    assert [j.value.replace(" ", "") for j in app.json] == ['{"index":0}', '{"index":1}']
    app.checkbox(key=DIFF).check().run()
    assert "-short\n+longer chunk" in app.code[2].value
    app.selectbox(key=SELECT).select(2).run()
    assert [c.value for c in app.code] == ["short", "short"]
    assert any("identical" in i.value for i in app.info)
    app.selectbox(key=SELECT).select(3).run()
    assert app.code[1].value == ""
    app.checkbox(key=COMPARE).uncheck().run()
    assert [c.value for c in app.code] == ["short"]
    assert not app.exception


def test_comparison_repairs_selection_and_handles_single_and_empty_chunk_sets():
    script = SCRIPT.replace("render_chunk_diagnostics(chunks)", """
import streamlit as st
if st.button("Replace"):
    st.session_state["replaced"] = True
if st.session_state.get("replaced"):
    chunks = chunks[:1]
render_chunk_diagnostics(chunks)
""")
    app = AppTest.from_string(script).run(timeout=30)
    app.checkbox(key=COMPARE).check().run()
    app.selectbox(key=SELECT).select(2).run()
    app.selectbox(key="chunk_diagnostics_chunk").select(2).run()
    assert app.selectbox(key=SELECT).value != 2
    app.button[0].click().run()
    assert [c.value for c in app.code] == ["short"]
    assert any("another chunk" in i.value for i in app.info)
    assert not any(s.key == SELECT for s in app.selectbox)
    assert not app.exception
    empty = AppTest.from_string(SCRIPT.replace("render_chunk_diagnostics(chunks)",
                                             "render_chunk_diagnostics([])")).run(timeout=30)
    assert not empty.exception
    assert not any(c.key == COMPARE for c in empty.checkbox)


def test_line_diff_keeps_case_spaces_and_final_newline_differences():
    # repr avoids embedding a real newline in the generated Python literal.
    script = SCRIPT[:SCRIPT.index("chunks =")] + "chunks = [Chunk(t, -1, -1, {}) for t in " + repr(
        ["Café \n", "café\n", "Café ", ""]
    ) + "]\nrender_chunk_diagnostics(chunks)\n"
    app = AppTest.from_string(script).run(timeout=30)
    app.checkbox(key=COMPARE).check().run()
    app.checkbox(key=DIFF).check().run()
    assert "-Café " in app.code[2].value
    assert "+café" in app.code[2].value
    app.selectbox(key=SELECT).select(2).run()
    assert app.code[2].value == "--- Chunk 1\n+++ Chunk 3\n@@ -1,2 +1 @@\n Café \n-"
    assert not app.exception
