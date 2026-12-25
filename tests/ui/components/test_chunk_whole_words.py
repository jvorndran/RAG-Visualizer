import json
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_whole_words_use_literal_unicode_boundaries_and_existing_case_policy():
    texts = ['cat', 'catapult', 'cat_1', 'a cat!', 'CAT dog', 'dog', 'Straße', 'STRASSEN',
             'café', 'caféine', '[x]', 'a[x]b', '']
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
              for i, t in enumerate(texts)]
    assert matching_chunk_indices(chunks, 'cat', whole_words=True) == [0, 3, 4]
    assert matching_chunk_indices(chunks, 'cat', whole_words=True, case_sensitive=True) == [0, 3]
    assert matching_chunk_indices(chunks, 'strasse', whole_words=True) == [6]
    assert matching_chunk_indices(chunks, 'café', whole_words=True) == [8]
    assert matching_chunk_indices(chunks, '[x]', whole_words=True) == [10]
    assert matching_chunk_indices(chunks, '.*', whole_words=True) == []
    assert matching_chunk_indices(chunks, 'cat dog', whole_words=True, all_search_terms=True) == [4]
    assert matching_chunk_indices(chunks, 'cat dog', whole_words=True,
                                  any_search_terms=True) == [0, 3, 4, 5]
    assert matching_chunk_indices(chunks, '', whole_words=True) == list(range(len(chunks)))
    assert matching_chunk_indices(chunks, ' \t ', whole_words=True,
                                  any_search_terms=True) == list(range(len(chunks)))
    assert matching_chunk_indices(chunks, 'cat', whole_words=True, excluded_text='ca') == []
    data = json.loads(serialize_chunk_selection(chunks, 'cat', 'doc', whole_words=True,
                                              sort_order='Longest first', min_chunk_number=2))
    assert data['whole_words'] is True
    assert [c['chunk_number'] for c in data['chunks']] == [5, 4]
    assert [c.text for c in chunks] == texts


def test_whole_word_control_invalidates_both_exports_and_resets():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(['catapult', 'cat'])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
'''
    key = 'chunk_explorer_whole_words_first'
    with patch('unravel.ui.components.chunk_explorer.st.download_button'):
        app = AppTest.from_string(script).run(timeout=30)
        app.text_input[0].set_value('cat').run()
        app.button[0].click().run()
        app.checkbox(key=key).check().run()
        assert len(app.selectbox[0].options) == 1 and app.selectbox[0].value == 1
        assert 'chunk_explorer_prepared_export' not in app.session_state
        app.button[0].click().run()
        prepared = app.session_state['chunk_explorer_prepared_export']
        assert prepared['text_data'] == 'Chunk 2\n\ncat'
        assert json.loads(prepared['data'])['whole_words'] is True
        app.checkbox(key=key).uncheck().run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        app.checkbox(key=key).check().run()
        app.session_state['generation'] = 'next'
        app.run()
        assert not app.checkbox(key='chunk_explorer_whole_words_next').value
        assert not app.exception


def test_casefold_expansions_cannot_create_word_boundaries_or_partial_character_matches():
    texts = ['İstanbul', 'stanbul', 'Straße', 'ß', 'ﬀ', 'xa a a']
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
              for i, t in enumerate(texts)]
    assert matching_chunk_indices(chunks, 'stanbul', whole_words=True) == [1]
    assert matching_chunk_indices(chunks, 'İSTANBUL', whole_words=True) == [0]
    assert matching_chunk_indices(chunks, 'i', whole_words=True) == []
    assert matching_chunk_indices(chunks, 's', whole_words=True) == []
    assert matching_chunk_indices(chunks, 'f', whole_words=True) == []
    assert matching_chunk_indices(chunks, 'ss', whole_words=True) == [3]
    assert matching_chunk_indices(chunks, 'ff', whole_words=True) == [4]
    assert matching_chunk_indices(chunks, 'strasse', whole_words=True) == [2]
    assert matching_chunk_indices(chunks, 'a a', whole_words=True) == [5]
    output = json.loads(serialize_chunk_selection(chunks, 'stanbul', None, whole_words=True))
    assert [c['chunk_number'] for c in output['chunks']] == [2]
