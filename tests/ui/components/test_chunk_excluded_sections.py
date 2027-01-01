import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_section_exclusions_use_exact_hierarchy_and_legacy_labels_without_mutation():
    metadata = [
        {"section_hierarchy": ["Manual", "Legal"]},
        {"Header 1": "Manual", "Header 6": "Legal"},
        {"section_hierarchy": "Legal"},
        {"section_hierarchy": ["Manual", "Usage"]},
        {},
        {"section_hierarchy": [], "Header 1": "Legal"},
        {"section_hierarchy": [None, 7, ""]},
        {"section_hierarchy": ["legal"]},
        {"section_hierarchy": 7},
    ]
    chunks = [SimpleNamespace(text="same", start_index=i, end_index=i + 4, metadata=value)
              for i, value in enumerate(metadata)]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, "", excluded_sections=["Legal"]) == [3, 4, 5, 6, 7, 8]
    assert matching_chunk_indices(chunks, "", excluded_sections=["Legal", "Usage"]) == [
        4, 5, 6, 7, 8,
    ]
    assert matching_chunk_indices(chunks, "", excluded_sections=["Manual"]) == [
        2, 4, 5, 6, 7, 8,
    ]
    assert matching_chunk_indices(chunks, "", excluded_sections=["missing"]) == list(range(9))
    assert matching_chunk_indices(chunks, "", excluded_sections=[]) == list(range(9))
    assert chunks == before


def test_section_exclusions_compose_before_deduplication_sorting_and_json_export():
    chunks = [
        SimpleNamespace(text=text, start_index=i, end_index=i + len(text), metadata=value)
        for i, (text, value) in enumerate([
            ("same", {"section_hierarchy": ["Manual", "Legal"], "element_type": "text"}),
            ("same", {"section_hierarchy": ["Manual", "Usage"], "element_type": "text"}),
            ("same", {"section_hierarchy": ["Manual", "Usage"], "element_type": "text"}),
            ("longer same", {"section_hierarchy": ["Manual"], "element_type": "text"}),
            ("same", {"section_hierarchy": ["Other"], "element_type": "text"}),
            ("same", {"section_hierarchy": ["Manual"], "element_type": "table"}),
        ])
    ]
    options = dict(excluded_sections=["Legal"], sections=["Manual"],
                   element_types=["text"], unique_text_only=True, sort_order="Longest first")
    assert matching_chunk_indices(chunks, "same", **options) == [3, 1]
    assert matching_chunk_indices(chunks, "", sections=["Legal"],
                                  excluded_sections=["Legal"]) == []
    assert matching_chunk_indices(chunks, "", repeated_text_only=True,
                                  excluded_sections=["Legal"], min_occurrences=5,
                                  max_occurrences=5, element_types=["text"]) == [1, 2, 4]
    data = json.loads(serialize_chunk_selection(chunks, "same", "manual.md", **options))
    assert data["excluded_sections"] == ["Legal"]
    assert data["count"] == 2
    assert [row["chunk_number"] for row in data["chunks"]] == [4, 2]
    assert data["chunks"][1] == dict(chunk_number=2, text="same", start_index=1, end_index=5)
    assert json.loads(serialize_chunk_selection(chunks, "", None))["excluded_sections"] == []


def test_section_exclusions_invalidate_all_downloads_and_reset_on_generation():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata=value)
          for i, (t, value) in enumerate([
              ('legal', {'section_hierarchy': ['Manual', 'Legal']}),
              ('usage', {'Header 1': 'Usage'}), ('unlabelled', {})])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
'''
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        assert not app.exception
        control = app.multiselect(key="chunk_explorer_excluded_sections_first")
        assert control.options == ["Legal", "Manual", "Usage"]
        app.button[0].click().run()
        previous = download.call_count
        app.multiselect(key="chunk_explorer_excluded_sections_first").set_value(["Legal"]).run()
        assert not app.exception
        assert download.call_count == previous
        assert "chunk_explorer_prepared_export" not in app.session_state
        assert app.selectbox[0].value == 1
        assert len(app.selectbox[0].options) == 2
        app.button[0].click().run()
        prepared = app.session_state["chunk_explorer_prepared_export"]
        assert prepared["excluded_sections"] == ["Legal"]
        assert prepared["text_data"] == "Chunk 2\n\nusage\n\n---\n\nChunk 3\n\nunlabelled"
        assert [json.loads(line)["chunk_number"] for line in
                prepared["jsonl_data"].splitlines()] == [2, 3]
        assert json.loads(prepared["data"])["excluded_sections"] == ["Legal"]
        app.multiselect(key="chunk_explorer_sections_first").set_value(["Legal"]).run()
        assert not app.selectbox and app.button[0].disabled
        assert "chunk_explorer_prepared_export" not in app.session_state
        app.multiselect(key="chunk_explorer_sections_first").set_value([]).run()
        app.session_state["generation"] = "next"
        app.run()
        assert not app.exception
        assert app.multiselect(key="chunk_explorer_excluded_sections_next").value == []
        assert len(app.selectbox[0].options) == 3
        assert "chunk_explorer_prepared_export" not in app.session_state
