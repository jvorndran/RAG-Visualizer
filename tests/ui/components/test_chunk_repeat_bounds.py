import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_repeat_bounds_count_full_generation_before_other_filters():
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
              for i, t in enumerate(['a', 'b', 'a', 'b', 'b', 'A', '', ''])]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, '', min_occurrences=2, max_occurrences=2) == [0, 2, 6, 7]
    assert matching_chunk_indices(chunks, '', max_occurrences=1) == [5]
    assert matching_chunk_indices(chunks, '', min_occurrences=3, min_chunk_number=4,
                                  unique_text_only=True) == [3]
    assert matching_chunk_indices(chunks, '', max_occurrences=1, repeated_text_only=True) == []
    assert matching_chunk_indices(chunks, '', min_occurrences=9) == []
    data = json.loads(serialize_chunk_selection(chunks, '', 'doc', min_occurrences=2,
                      max_occurrences=3, unique_text_only=True, sort_order='Most repeated first'))
    assert [c['chunk_number'] for c in data['chunks']] == [2, 1, 7]
    assert data['min_occurrences'] == 2 and data['max_occurrences'] == 3
    assert data['chunks'][0]['text'] == 'b' and data['chunks'][0]['start_index'] == 1
    assert matching_chunk_indices([], '', min_occurrences=2) == []
    assert chunks == before


def test_repeat_bounds_ui_invalidation_range_and_generation():
    script = """
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(['once', 'repeat', 'repeat'])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
"""
    with patch('unravel.ui.components.chunk_explorer.st.download_button'):
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        app.number_input(key='chunk_explorer_min_occurrences_first').set_value(2).run()
        assert not app.exception
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.selectbox[0].options[0].startswith('Chunk 2 ')
        app.button[0].click().run()
        prepared = app.session_state['chunk_explorer_prepared_export']
        assert [r['chunk_number'] for r in json.loads(prepared['data'])['chunks']] == [2, 3]
        assert prepared['text_data'].startswith('Chunk 2\n\nrepeat')
        app.number_input(key='chunk_explorer_max_occurrences_first').set_value(1).run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.error[0].value == 'Minimum occurrences must not exceed maximum occurrences.'
        app.session_state['generation'] = 'next'
        app.run()
        assert app.number_input(key='chunk_explorer_min_occurrences_next').value == 1
        assert app.number_input(key='chunk_explorer_max_occurrences_next').value is None
        assert not app.exception
