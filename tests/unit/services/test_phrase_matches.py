"""Phrase evidence uses the same literal matching as coverage counts."""
from types import SimpleNamespace

from unravel.services.retrieval.comparison import phrase_matches, snapshot_retrieval


def test_matches_preserve_raw_evidence_rank_ids_and_casefold_semantics():
    run = snapshot_retrieval("query", [
        SimpleNamespace(index=90, text="skip", score=0.9),
        SimpleNamespace(index=4, text="Straße STRASSE", score=0.0),
        SimpleNamespace(index=4, text="Straße STRASSE", score=99),
        SimpleNamespace(index=2, text="  STRASSE\n", score=0.1),
        SimpleNamespace(index=1, text="[a].*", score=0.5),
    ], {})
    before = run.chunks
    assert phrase_matches(run, "  strasse  ") == (run.chunks[1], run.chunks[2])
    assert [(c.rank, c.index, c.text, c.score) for c in phrase_matches(run, "Straße")] == [
        (2, 4, "Straße STRASSE", 0.0), (3, 2, "  STRASSE\n", 0.1)]
    assert phrase_matches(run, "[a].*") == (run.chunks[3],)
    assert phrase_matches(run, "[a]xx") == ()
    assert phrase_matches(run, " ") == ()
    assert run.chunks == before


def test_matches_do_not_join_chunks_or_normalize_unicode_and_allow_empty_runs():
    run = snapshot_retrieval("query", [SimpleNamespace(index=i, text=t, score=0.5)
        for i, t in enumerate(["alpha", "beta", "é"])], {})
    assert phrase_matches(run, "alpha beta") == ()
    assert phrase_matches(run, "é") == ()
    assert phrase_matches(run, "é") == (run.chunks[2],)
    assert phrase_matches(snapshot_retrieval("query", [], {}), "alpha") == ()
