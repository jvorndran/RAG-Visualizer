import json
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


def test_source_end_bounds_are_inclusive_and_reject_invalid_spans_only_when_active():
    chunks = [SimpleNamespace(text='same', start_index=start, end_index=end, metadata={})
              for start, end in [(8, 10), (0, 0), (8, 10), (-1, 3), (True, 4),
                                 (2, 1), (None, 4), (0, True), (0, None), (0, 1.5)]]
    assert matching_chunk_indices(chunks, '') == list(range(10))
    assert matching_chunk_indices(chunks, '', min_source_end=0) == [0, 1, 2]
    assert matching_chunk_indices(chunks, '', max_source_end=0) == [1]
    assert matching_chunk_indices(chunks, '', min_source_end=10, max_source_end=10) == [0, 2]
    assert matching_chunk_indices(chunks, '', min_source_end=11) == []
    assert matching_chunk_indices(chunks, '', min_source_start=8, max_source_end=10) == [0, 2]
    assert matching_chunk_indices(chunks, '', min_source_end=10, unique_text_only=True,
                                  min_chunk_number=2) == [2]
    data = json.loads(serialize_chunk_selection(chunks, '', 'doc', max_source_end=0))
    assert data['min_source_end'] is None and data['max_source_end'] == 0
    assert [c['chunk_number'] for c in data['chunks']] == [2]
    assert chunks[0].start_index == 8 and chunks[1].text == 'same'


def test_source_bounds_invalidate_exports_validate_ranges_and_reset():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=s, end_index=s+1, metadata={})
          for t, s in [('later', 9), ('earlier', 1)]]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
'''
    with patch('unravel.ui.components.chunk_explorer.st.download_button'):
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        app.number_input(key='chunk_explorer_min_source_end_first').set_value(10).run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert len(app.selectbox[0].options) == 1
        app.button[0].click().run()
        prepared = app.session_state['chunk_explorer_prepared_export']
        assert prepared['text_data'].startswith('Chunk 1\n\n')
        assert json.loads(prepared['data'])['min_source_end'] == 10
        app.number_input(key='chunk_explorer_max_source_end_first').set_value(1).run()
        assert any('Minimum source end' in e.value for e in app.error)
        assert not app.selectbox
        assert 'chunk_explorer_prepared_export' not in app.session_state
        app.session_state['generation'] = 'next'
        app.run()
        assert app.number_input(key='chunk_explorer_min_source_end_next').value is None
        assert app.number_input(key='chunk_explorer_max_source_end_next').value is None
        assert not app.exception
