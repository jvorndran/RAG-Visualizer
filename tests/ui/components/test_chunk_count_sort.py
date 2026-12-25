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
    ('Fewest words first', [0, 1, 2, 4, 3]),
    ('Most words first', [3, 2, 4, 1, 0]),
    ('Fewest lines first', [0, 1, 3, 2, 4]),
    ('Most lines first', [2, 4, 1, 3, 0]),
])
def test_count_order_preserves_ties_offsets_and_filter_semantics(order, expected):
    chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
              for i, t in enumerate(['', 'longword', 'a\nb\n', 'a b c', 'x\r\ny'])]
    before = deepcopy(chunks)
    assert matching_chunk_indices(chunks, '', sort_order=order) == expected
    selected = matching_chunk_indices(chunks, '', sort_order=order, min_words=2,
                                      max_lines=2, min_chunk_number=3)
    assert selected == [i for i in expected if i in [2, 3, 4]]
    data = json.loads(serialize_chunk_selection(chunks, '', 'doc', sort_order=order))
    assert data['sort_order'] == order
    assert [r['chunk_number'] for r in data['chunks']] == [i+1 for i in expected]
    assert [r['text'] for r in data['chunks']] == [chunks[i].text for i in expected]
    assert [r['start_index'] for r in data['chunks']] == expected
    assert serialize_chunk_text(chunks, expected).startswith(f'Chunk {expected[0]+1}\n\n')
    assert matching_chunk_indices([], '', sort_order=order) == []
    assert chunks == before


def test_count_sort_controls_invalidate_downloads_and_reset_with_generation():
    script = '''
import streamlit as st
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(['one two', 'longword', 'a\\nb\\nc'])]
render_chunk_explorer(chunks, st.session_state.get('generation', 'first'))
'''
    with patch('unravel.ui.components.chunk_explorer.st.download_button') as download:
        app = AppTest.from_string(script).run(timeout=30)
        app.button[0].click().run()
        calls = download.call_count
        app.radio(key="chunk_explorer_sort_first").set_value('Most words first').run()
        assert not app.exception
        assert download.call_count == calls
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.selectbox[0].options[0].startswith('Chunk 3 ')
        app.button[0].click().run()
        assert json.loads(download.call_args.kwargs['data'])['sort_order'] == 'Most words first'
        app.radio(key="chunk_explorer_sort_first").set_value('Fewest lines first').run()
        assert 'chunk_explorer_prepared_export' not in app.session_state
        assert app.selectbox[0].options[0].startswith('Chunk 1 ')
        app.session_state['generation'] = 'next'
        app.run()
        assert app.radio(key="chunk_explorer_sort_next").value == 'Original order'
        assert not app.exception
