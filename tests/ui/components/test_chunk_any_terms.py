import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_any_terms_are_literal_casefolded_and_compose_with_existing_filters():
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i + len(t), metadata={})
              for i, t in enumerate(['alpha', 'BETA', 'alpha beta', 'other', '', 'Straße [x]',
                                     'alpha'])]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, 'alpha beta', any_search_terms=True) == [0, 1, 2, 6]
    assert matching_chunk_indices(chunks, ' alpha\talpha ', any_search_terms=True) == [0, 2, 6]
    assert matching_chunk_indices(chunks, 'strasse [x]', any_search_terms=True) == [5]
    assert matching_chunk_indices(chunks, '.* missing', any_search_terms=True) == []
    assert matching_chunk_indices(chunks, 'alpha beta', any_search_terms=True,
                                  case_sensitive=True) == [0, 2, 6]
    assert matching_chunk_indices(chunks, 'alpha beta', any_search_terms=True,
                                  excluded_text='beta', repeated_text_only=True,
                                  unique_text_only=True, min_chunk_number=2) == [6]
    assert matching_chunk_indices(chunks, ' \t ', any_search_terms=True) == list(range(7))
    assert matching_chunk_indices([], 'alpha beta', any_search_terms=True) == []
    data = json.loads(serialize_chunk_selection(
        chunks, 'beta alpha', 'doc', any_search_terms=True, sort_order='Longest first',
    ))
    assert data['any_search_terms'] is True and data['all_search_terms'] is False
    assert [c['chunk_number'] for c in data['chunks']] == [3, 1, 7, 2]
    assert chunks == before


def test_search_mode_selection_exports_invalidates_and_resets():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(['alpha beta', 'beta alpha', 'alpha'])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
'''
    key = 'chunk_explorer_search_mode_first'
    with patch('unravel.ui.components.chunk_explorer.st.download_button'):
        app = AppTest.from_string(script).run(timeout=30)
        app.text_input[0].set_value('alpha beta').run()
        assert app.radio(key=key).value == 'Literal phrase'
        assert len(app.selectbox[0].options) == 1
        app.button[0].click().run()
        app.radio(key=key).set_value('Any term').run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert len(app.selectbox[0].options) == 3
        app.button[0].click().run()
        export = app.session_state['chunk_explorer_prepared_export']
        assert json.loads(export['data'])['any_search_terms'] is True
        assert export['text_data'].startswith('Chunk 1\n\nalpha beta')
        app.radio(key=key).set_value('All terms').run()
        assert len(app.selectbox[0].options) == 2
        assert 'chunk_explorer_prepared_export' not in app.session_state
        app.radio(key=key).set_value('Any term').run()
        app.session_state['generation'] = 'next'
        app.run()
        assert app.radio(key='chunk_explorer_search_mode_next').value == 'Literal phrase'
        assert not app.exception
