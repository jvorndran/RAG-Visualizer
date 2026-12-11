from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.ui.components.test_chunk_diagnostics import SCRIPT


def test_distribution_is_optional_and_independent_of_character_threshold():
    with patch("unravel.ui.components.chunk_diagnostics.st.vega_lite_chart") as chart:
        app = AppTest.from_string(SCRIPT).run(timeout=30)
        assert not app.exception
        chart.assert_not_called()
        app.checkbox(key="chunk_diagnostics_distribution").check().run()
        assert not app.exception
        data, spec = chart.call_args.args
        assert sum(row["chunks"] for row in data) == 4
        assert spec["encoding"]["x"]["sort"] is None
        assert data[0] == {"range": "0–1", "chunks": 1}
        app.selectbox(key="chunk_diagnostics_size").select("At least").run()
        app.number_input(key="chunk_diagnostics_threshold").set_value(99).run()
        assert chart.call_args.args[0] == data
        app.selectbox(key="chunk_diagnostics_bins").select(5).run()
        assert len(chart.call_args.args[0]) <= 5
        assert sum(row["chunks"] for row in chart.call_args.args[0]) == 4
        assert not app.exception
        assert "No chunks match" in app.info[0].value
        chart.reset_mock()
        app.checkbox(key="chunk_diagnostics_distribution").uncheck().run()
        chart.assert_not_called()


def test_distribution_refreshes_on_replacement_and_handles_empty_sets():
    script = SCRIPT.replace("render_chunk_diagnostics(chunks)", '''
import streamlit as st
if st.button("Replace"):
    st.session_state["replaced"] = True
if st.session_state.get("replaced"):
    chunks = [Chunk("", -1, -1, {})]
render_chunk_diagnostics(chunks)
''')
    with patch("unravel.ui.components.chunk_diagnostics.st.vega_lite_chart") as chart:
        app = AppTest.from_string(script).run(timeout=30)
        app.checkbox(key="chunk_diagnostics_distribution").check().run()
        app.button[0].click().run()
        assert not app.exception
        assert chart.call_args.args[0] == [{"range": "0–0", "chunks": 1}]
        chart.reset_mock()
        empty = AppTest.from_string(SCRIPT.replace("render_chunk_diagnostics(chunks)",
                                                  "render_chunk_diagnostics([])")).run(timeout=30)
        assert not empty.exception
        chart.assert_not_called()
