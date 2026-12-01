"""Phrase coverage at each retrieval depth uses full immutable snapshots."""

from tests.unit.services.test_phrase_coverage import snapshot
from unravel.services.retrieval.comparison import phrase_coverage_profile


def test_profile_tracks_shared_gained_lost_and_never_matched_phrases():
    baseline = snapshot(["red", "blue", "lost", "red"])
    current = snapshot(["blue new", "red"])
    before = (baseline.chunks, current.chunks)
    rows = phrase_coverage_profile(baseline, current, "red\nblue\nlost\nnew\nmissing\nRED")
    assert rows == [
        {"Depth": 1, "Phrases": 5, "Baseline covered": 1, "Current covered": 2,
         "Shared covered": 0, "Gained": 2, "Lost": 1},
        {"Depth": 2, "Phrases": 5, "Baseline covered": 2, "Current covered": 3,
         "Shared covered": 2, "Gained": 1, "Lost": 0},
        {"Depth": 3, "Phrases": 5, "Baseline covered": 3, "Current covered": 3,
         "Shared covered": 2, "Gained": 1, "Lost": 1},
        {"Depth": 4, "Phrases": 5, "Baseline covered": 3, "Current covered": 3,
         "Shared covered": 2, "Gained": 1, "Lost": 1},
    ]
    assert (baseline.chunks, current.chunks) == before


def test_profile_handles_blank_inputs_empty_runs_and_literal_unicode_matching():
    baseline = snapshot(["Straße STRASSE", "[a].*", "alpha", "beta", "é"])
    empty = snapshot([])
    phrases = "STRASSE\n Straße\n[a].*\nalpha beta\né\né"
    rows = phrase_coverage_profile(baseline, empty, phrases)
    assert [r["Baseline covered"] for r in rows] == [1, 2, 2, 2, 3]
    assert all(r["Current covered"] == r["Shared covered"] == r["Gained"] == 0 for r in rows)
    assert all(r["Lost"] == r["Baseline covered"] and r["Phrases"] == 5 for r in rows)
    reverse = phrase_coverage_profile(empty, baseline, phrases)
    assert [r["Gained"] for r in reverse] == [1, 2, 2, 2, 3]
    assert phrase_coverage_profile(empty, empty, "red") == []
    assert phrase_coverage_profile(baseline, baseline, " \n\t") == []
