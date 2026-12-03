"""Depth JSON follows captured runs and phrase inputs through the baseline lifecycle."""

import json
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.ui.components.test_comparison_exclude_text import APP

KEY = "retrieval_comparison_phrase_profile_download"


def test_depth_download_is_opt_in_and_tracks_filters_empty_inputs_and_repin():
    app = AppTest.from_string(APP, default_timeout=30)
    app.session_state["results"] = [(9, "red private", 0.8), (2, "blue", 0.7)]
    with patch("unravel.ui.components.retrieval_comparison.st.download_button") as download:
        app.run().button(key="retrieval_comparison_pin").click().run()
        app.session_state["results"] = [(2, "blue", 0.0)]
        app.run().checkbox(key="retrieval_comparison_phrases").check().run()
        app.text_area(key="retrieval_comparison_phrase_text").input("red\nblue\nmissing").run()
        assert not any(c.kwargs["key"] == KEY for c in download.call_args_list)
        app.checkbox(key="retrieval_comparison_phrase_profile").check().run()

        def button():
            return [c.kwargs for c in download.call_args_list if c.kwargs["key"] == KEY][-1]

        assert button()["file_name"] == "retrieval-phrase-coverage-depth.json"
        assert button()["mime"] == "application/json"
        payload = json.loads(button()["data"])
        assert payload["phrase_count"] == 3 and payload["count"] == 2
        assert [r["baseline_covered"] for r in payload["profile"]] == [1, 2]
        assert [r["current_covered"] for r in payload["profile"]] == [1, 1]
        app.text_input(key="retrieval_comparison_search").input("absent").run()
        app.number_input(key="retrieval_comparison_top_ranks").set_value(1).run()
        assert json.loads(button()["data"]) == payload
        app.session_state["results"] = []
        app.run()
        assert all(r["current_covered"] == 0 for r in json.loads(button()["data"])["profile"])
        app.session_state["results"] = [(3, "red", 0.0)]
        app.run().button(key="retrieval_comparison_pin").click().run()
        assert json.loads(button()["data"])["profile"] == [
            {"depth": 1, "phrases": 3, "baseline_covered": 1, "current_covered": 1,
             "shared_covered": 1, "gained": 0, "lost": 0},
        ]
        app.text_area(key="retrieval_comparison_phrase_text").input(" \n").run()
        assert json.loads(button()["data"])["profile"] == []
        download.reset_mock()
        app.checkbox(key="retrieval_comparison_phrase_profile").uncheck().run()
        assert not any(c.kwargs["key"] == KEY for c in download.call_args_list)
        app.checkbox(key="retrieval_comparison_phrase_profile").check().run()
        download.reset_mock()
        app.checkbox(key="retrieval_comparison_phrases").uncheck().run()
        assert not any(c.kwargs["key"] == KEY for c in download.call_args_list)
        app.checkbox(key="retrieval_comparison_phrases").check().run()
        app.checkbox(key="retrieval_comparison_phrase_profile").check().run()
        download.reset_mock()
        app.button(key="retrieval_comparison_clear").click().run()
        assert not download.called and not app.exception
