import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from unravel.ui.components.chunk_explorer import serialize_chunk_jsonl


def test_jsonl_preserves_raw_text_offsets_order_and_excludes_metadata():
    chunks = [SimpleNamespace(text=text, start_index=start, end_index=end,
                              metadata={"private": "not exported"})
              for text, start, end in [("é\n\"x\"\r\n", -1, -1), ("", 0, 0), ("雪", 3, 4)]]
    before = deepcopy(chunks)
    result = serialize_chunk_jsonl(chunks, [2, 0, 1], "source\nfile.txt")
    rows = [json.loads(line) for line in result.splitlines()]
    assert len(rows) == 3
    assert [row["chunk_number"] for row in rows] == [3, 1, 2]
    assert rows[1] == {"schema_version": 1, "document": "source\nfile.txt",
                       "chunk_number": 1, "text": chunks[0].text,
                       "start_index": -1, "end_index": -1}
    assert rows[2]["text"] == "" and rows[2]["start_index"] == 0
    assert result.endswith("\n") and "雪" in result
    assert serialize_chunk_jsonl(chunks, [], None) == ""
    assert json.loads(serialize_chunk_jsonl(chunks, [0], None))["document"] is None
    assert chunks == before


def test_jsonl_download_uses_filtered_order_and_invalidates_with_filters():
    script = '''
from types import SimpleNamespace
from unravel.ui.components.chunk_explorer import render_chunk_explorer
chunks = [SimpleNamespace(text=t, start_index=i, end_index=i+len(t), metadata={})
          for i, t in enumerate(["match", "other", "match longest"])]
render_chunk_explorer(chunks, "first", "doc.txt")
'''
    with patch("unravel.ui.components.chunk_explorer.st.download_button") as download:
        app = AppTest.from_string(script).run(timeout=30)
        app.text_input[0].set_value("match").run()
        app.radio(key="chunk_explorer_sort_first").set_value("Longest first").run()
        app.button[0].click().run()
        call = next(c for c in download.call_args_list
                    if c.kwargs.get("file_name") == "chunks.jsonl")
        assert call.kwargs["mime"] == "application/x-ndjson"
        rows = [json.loads(line) for line in call.kwargs["data"].splitlines()]
        assert [row["chunk_number"] for row in rows] == [3, 1]
        assert [row["text"] for row in rows] == ["match longest", "match"]
        count = download.call_count
        app.text_input[0].set_value("missing").run()
        assert download.call_count == count
        assert app.button[0].disabled
        assert "chunk_explorer_prepared_export" not in app.session_state
        assert not app.exception
