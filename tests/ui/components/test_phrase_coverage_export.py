"""Phrase JSON downloads follow inputs and baseline lifecycle, not visible filters."""

import json
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.ui.components.test_comparison_exclude_text import APP

KEY = "retrieval_comparison_phrase_download"


def test_phrase_download_tracks_inputs_empty_runs_filters_and_repin():
    app = AppTest.from_string(APP, default_timeout=30)
    app.session_state["results"] = [(9, "red private", 0.8), (2, "blue", 0.7)]
    with patch("unravel.ui.components.retrieval_comparison.st.download_button") as download:
        app.run().button(key="retrieval_comparison_pin").click().run()
        assert not any(c.kwargs["key"] == KEY for c in download.call_args_list)
        app.session_state["results"] = [(2, "blue", 0.1)]
        app.run().checkbox(key="retrieval_comparison_phrases").check().run()
        app.text_area(key="retrieval_comparison_phrase_text").input("red\nblue").run()
        calls = [c.kwargs for c in download.call_args_list if c.kwargs["key"] == KEY]
        assert calls
        button = calls[-1]
        assert button["mime"] == "application/json"
        assert button["file_name"] == "retrieval-phrase-coverage.json"
        payload = json.loads(button["data"])
        assert payload["phrases"][0]["current_first_rank"] is None
        assert payload["phrases"][1]["first_rank_change"] == 1
        app.text_input(key="retrieval_comparison_search").input("absent").run()
        download.reset_mock()
        app.run()
        assert json.loads(download.call_args.kwargs["data"]) == payload
        app.session_state["results"] = []
        app.run()
        assert all(row["current_chunks"] == 0 for row in json.loads(
            download.call_args.kwargs["data"])["phrases"])
        app.session_state["results"] = [(3, "red", 0)]
        app.run().button(key="retrieval_comparison_pin").click().run()
        assert json.loads(download.call_args.kwargs["data"])["phrases"][0]["first_rank_change"] == 0
        app.text_area(key="retrieval_comparison_phrase_text").input(" \n").run()
        assert json.loads(download.call_args.kwargs["data"])["count"] == 0
        download.reset_mock()
        app.checkbox(key="retrieval_comparison_phrases").uncheck().run()
        assert not download.called
        app.button(key="retrieval_comparison_clear").click().run()
        assert not download.called and not app.exception
