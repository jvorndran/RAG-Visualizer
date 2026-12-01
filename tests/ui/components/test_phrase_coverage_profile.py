"""Depth coverage follows phrase inputs and baseline lifecycle."""

from streamlit.testing.v1 import AppTest

from tests.ui.components.test_comparison_exclude_text import APP

KEY = "retrieval_comparison_phrase_profile"


def test_depth_profile_is_opt_in_and_uses_full_runs_through_filters_empty_and_repin():
    app = AppTest.from_string(APP, default_timeout=30)
    app.session_state["results"] = [(9, "red", 0.8), (2, "blue", 0.7)]
    app.run().button(key="retrieval_comparison_pin").click().run()
    app.session_state["results"] = [(2, "blue", 0.0)]
    app.run().checkbox(key="retrieval_comparison_phrases").check().run()
    app.text_area(key="retrieval_comparison_phrase_text").input("red\nblue\nmissing").run()
    assert not app.checkbox(key=KEY).value
    app.checkbox(key=KEY).check().run()
    profile = app.dataframe[1].value
    assert list(profile["Depth"]) == [1, 2]
    assert list(profile["Baseline covered"]) == [1, 2]
    assert list(profile["Current covered"]) == [1, 1]
    app.text_input(key="retrieval_comparison_search").input("absent").run()
    app.number_input(key="retrieval_comparison_top_ranks").set_value(1).run()
    assert app.dataframe[1].value.equals(profile)
    app.session_state["results"] = []
    app.run()
    assert list(app.dataframe[1].value["Current covered"]) == [0, 0]
    app.session_state["results"] = [(3, "red", 0.0)]
    app.run().button(key="retrieval_comparison_pin").click().run()
    assert list(app.dataframe[1].value["Shared covered"]) == [1]
    app.text_area(key="retrieval_comparison_phrase_text").input(" \n").run()
    assert not app.dataframe
    app.checkbox(key=KEY).uncheck().run()
    app.checkbox(key="retrieval_comparison_phrases").uncheck().run()
    assert not any(c.key == KEY for c in app.checkbox)
    app.button(key="retrieval_comparison_clear").click().run()
    assert not app.exception
