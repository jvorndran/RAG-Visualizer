import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import (
    matching_chunk_indices,
    serialize_chunk_selection,
    serialize_chunk_text,
)


@pytest.mark.parametrize(('order', 'expected'), [
    ('Most repeated first', [1, 3, 6, 0, 5, 2, 4]),
    ('Least repeated first', [2, 4, 0, 5, 1, 3, 6]),
])
def test_repeat_order_counts_full_generation_then_filters_and_deduplicates(order, expected):
    texts = ['A', 'b', 'B', 'b', '', 'A', 'b']
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
              for i, t in enumerate(texts)]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, '', sort_order=order) == expected
    selected = matching_chunk_indices(chunks, '', sort_order=order, min_chunk_number=3,
                                      max_chunk_number=6, unique_text_only=True)
    assert selected == [i for i in expected if i in [2, 3, 4, 5]]
    data = json.loads(serialize_chunk_selection(chunks, '', 'doc', sort_order=order))
    assert data['sort_order'] == order
    assert [r['chunk_number'] for r in data['chunks']] == [i+1 for i in expected]
    assert [r['text'] for r in data['chunks']] == [texts[i] for i in expected]
    assert [r['start_index'] for r in data['chunks']] == expected
    assert serialize_chunk_text(chunks, expected).startswith(f'Chunk {expected[0]+1}\n\n')
    assert matching_chunk_indices([], '', sort_order=order) == []
    assert chunks == before


def test_repeat_sort_updates_selection_downloads_and_generation():
    script = """
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(['once', 'repeat', 'repeat'])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
"""
    with patch('unravel.ui.components.chunk_explorer.st.download_button') as download:
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        calls = download.call_count
        app.radio(key="chunk_explorer_sort_first").set_value('Most repeated first').run()
        assert not app.exception
        assert download.call_count == calls
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.selectbox[0].options[0].startswith('Chunk 2 ')
        app.button[0].click().run()
        prepared = app.session_state['chunk_explorer_prepared_export']
        assert [r['chunk_number'] for r in json.loads(prepared['data'])['chunks']] == [2, 3, 1]
        assert prepared['text_data'].startswith('Chunk 2\n\nrepeat')
        app.radio(key="chunk_explorer_sort_first").set_value('Least repeated first').run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.selectbox[0].options[0].startswith('Chunk 1 ')
        app.session_state['generation'] = 'next'
        app.run()
        assert app.radio(key="chunk_explorer_sort_next").value == 'Original order'
        assert not app.exception
