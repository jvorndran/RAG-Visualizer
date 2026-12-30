import json
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_excluded_types_match_any_reported_label_and_compose_before_deduplication():
    chunks = [SimpleNamespace(text='same', start_index=i, end_index=i+1,
                              metadata={'element_type': kind})
              for i, kind in enumerate(['table', ['text', 'table'], 'text', None, 9, 'code'])]
    assert matching_chunk_indices(chunks, '', excluded_element_types=['table']) == [2, 3, 4, 5]
    assert matching_chunk_indices(chunks, '', excluded_element_types=['table', 'code'],
                                  unique_text_only=True) == [2]
    assert matching_chunk_indices(chunks, '', excluded_element_types=['table'],
                                  element_types=['text']) == [2]
    assert matching_chunk_indices(chunks, '', excluded_element_types=['missing']) == list(range(6))
    data = json.loads(serialize_chunk_selection(chunks, '', 'doc',
                                               excluded_element_types=['table']))
    assert data['excluded_element_types'] == ['table']
    assert [c['chunk_number'] for c in data['chunks']] == [3, 4, 5, 6]
    assert chunks[1].metadata['element_type'] == ['text', 'table']


def test_type_exclusions_invalidate_all_downloads_and_reset_on_generation():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+1,
          metadata={'element_type': kind}) for i, (t, kind) in
          enumerate([('table', 'table'), ('code', 'code'), ('plain', None)])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
'''
    with patch('unravel.ui.components.chunk_explorer.st.download_button') as download:
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        previous = download.call_count
        app.multiselect(key='chunk_explorer_excluded_types_first').set_value(['table']).run()
        assert download.call_count == previous
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert len(app.selectbox[0].options) == 2
        app.button[0].click().run()
        prepared = app.session_state['chunk_explorer_prepared_export']
        assert prepared['text_data'].startswith('Chunk 2\n\n')
        assert json.loads(prepared['jsonl_data'].splitlines()[0])['chunk_number'] == 2
        assert json.loads(prepared['data'])['excluded_element_types'] == ['table']
        app.session_state['generation'] = 'next'
        app.run()
        assert not app.exception
        assert app.multiselect(key='chunk_explorer_excluded_types_next').value == []
        assert 'chunk_explorer_prepared_export' not in app.session_state
