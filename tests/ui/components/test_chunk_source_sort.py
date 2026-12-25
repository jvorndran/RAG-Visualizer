import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import matching_chunk_indices, serialize_chunk_selection


@pytest.mark.parametrize(('order', 'expected'), [
    ('Earliest source position first', [1, 0, 2, 3, 4, 5, 6]),
    ('Latest source position first', [0, 2, 1, 3, 4, 5, 6]),
])
def test_source_sort_keeps_invalid_offsets_last_and_stable_ties(order, expected):
    chunks = [SimpleNamespace(text='same', start_index=start, end_index=end, metadata={})
              for start, end in [(8, 10), (0, 0), (8, 9), (-1, 3), (True, 4), (2, 1), (None, 4)]]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, '', sort_order=order) == expected
    assert matching_chunk_indices(chunks, '', sort_order=order, unique_text_only=True) == [0]
    assert matching_chunk_indices(chunks, '', sort_order=order, min_chunk_number=2,
                                  max_chunk_number=3) == [i for i in expected if i in (1, 2)]
    result = json.loads(serialize_chunk_selection(chunks, '', 'doc', sort_order=order))
    assert [row['chunk_number'] for row in result['chunks']] == [i + 1 for i in expected]
    assert chunks == before
    assert matching_chunk_indices([], '', sort_order=order) == []


def test_source_sort_reorders_inspection_and_downloads_and_resets():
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
        app.radio(key="chunk_explorer_sort_first").set_value('Earliest source position first').run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.selectbox[0].options[0].startswith('Chunk 2')
        app.button[0].click().run()
        prepared = app.session_state['chunk_explorer_prepared_export']
        assert prepared['text_data'].startswith('Chunk 2\n\n')
        assert json.loads(prepared['data'])['sort_order'] == 'Earliest source position first'
        app.session_state['generation'] = 'next'
        app.run()
        assert app.radio(key="chunk_explorer_sort_next").value == 'Original order'
        assert not app.exception
