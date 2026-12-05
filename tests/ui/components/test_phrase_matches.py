"""Inspect complete phrase evidence through filters and baseline lifecycle."""
from streamlit.testing.v1 import AppTest

from tests.ui.components.test_comparison_exclude_text import APP

KEY = "retrieval_comparison_phrase_matches"
SELECT = "retrieval_comparison_phrase_selected"


def test_phrase_inspection_shows_raw_full_run_evidence_and_refreshes_selection():
    app = AppTest.from_string(APP, default_timeout=30)
    app.session_state["results"] = [(90, "Straße STRASSE", 0.9), (4, "blue", 0.8)]
    app.run().button(key="retrieval_comparison_pin").click().run()
    app.session_state["results"] = [(2, "blue", 0.1), (8, " strasse\n", 0.0)]
    app.run().checkbox(key="retrieval_comparison_phrases").check().run()
    app.text_area(key="retrieval_comparison_phrase_text").input(
        " Straße \nSTRASSE\nblue\nmissing"
    ).run()
    assert not app.checkbox(key=KEY).value
    app.checkbox(key=KEY).check().run()
    assert app.selectbox(key=SELECT).options == ["Straße", "blue", "missing"]
    frame = app.dataframe[1].value
    assert list(frame["Run"]) == ["Baseline", "Current"]
    assert list(frame["Rank"]) == [1, 2]
    assert list(frame["Chunk"]) == [90, 8]
    assert list(frame["Text"]) == ["Straße STRASSE", " strasse\n"]
    app.text_input(key="retrieval_comparison_search").input("absent").run()
    assert app.dataframe[1].value.equals(frame)
    app.selectbox(key=SELECT).select("blue").run()
    assert list(app.dataframe[1].value["Chunk"]) == [4, 2]
    app.selectbox(key=SELECT).select("missing").run()
    assert any("No chunks match" in i.value for i in app.info)
    app.text_area(key="retrieval_comparison_phrase_text").input("blue").run()
    assert app.selectbox(key=SELECT).value == "blue"
    app.session_state["results"] = []
    app.run()
    assert list(app.dataframe[1].value["Run"]) == ["Baseline"]
    app.session_state["results"] = [(77, "blue new", 0.0)]
    app.run().button(key="retrieval_comparison_pin").click().run()
    assert list(app.dataframe[1].value["Chunk"]) == [77, 77]
    assert list(app.dataframe[1].value["Text"]) == ["blue new", "blue new"]
    app.text_area(key="retrieval_comparison_phrase_text").input(" ").run()
    assert not any(s.key == SELECT for s in app.selectbox)
    app.checkbox(key=KEY).uncheck().run()
    app.checkbox(key="retrieval_comparison_phrases").uncheck().run()
    app.button(key="retrieval_comparison_clear").click().run()
    app.session_state["results"] = [(3, "fresh", 0.1)]
    app.run().button(key="retrieval_comparison_pin").click().run()
    assert not app.checkbox(key="retrieval_comparison_phrases").value
    assert not app.exception
