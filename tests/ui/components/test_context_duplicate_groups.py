"""Duplicate locations use complete snapshots and follow baseline lifecycle."""

from streamlit.testing.v1 import AppTest

from tests.ui.components.test_context_redundancy_controls import APP

KEY = "retrieval_comparison_duplicate_groups"


def test_group_inspection_is_opt_in_and_ignores_filters_through_empty_and_repin():
    app = AppTest.from_string(APP, default_timeout=30).run()
    app.button(key="retrieval_comparison_pin").click().run()
    app.checkbox(key="retrieval_comparison_redundancy").check().run()
    assert not app.checkbox(key=KEY).value
    app.session_state["texts"] = ["xy", "z", "xy", "xy"]
    app.run().checkbox(key=KEY).check().run()
    frame = app.dataframe[1].value
    assert list(frame["Run"]) == ["Baseline", "Current"]
    assert list(frame["Ranks"]) == ["1, 2", "1, 3, 4"]
    assert list(frame["Chunk IDs"]) == ["0, 1", "0, 2, 3"]
    assert list(frame["Text"]) == ["abc", "xy"]
    app.text_input(key="retrieval_comparison_search").input("absent").run()
    assert app.dataframe[1].value.equals(frame)
    app.session_state["texts"] = []
    app.run()
    assert list(app.dataframe[1].value["Run"]) == ["Baseline"]
    app.session_state["texts"] = ["unique"]
    app.run().button(key="retrieval_comparison_pin").click().run()
    assert len(app.dataframe) == 1
    assert any("No repeated text groups" in item.value for item in app.info)
    app.checkbox(key=KEY).uncheck().run()
    app.checkbox(key="retrieval_comparison_redundancy").uncheck().run()
    assert not any(c.key == KEY for c in app.checkbox)
    app.button(key="retrieval_comparison_clear").click().run()
    assert not app.exception
