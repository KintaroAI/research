"""Independent checks on return trips, terminal steps and paired dream scores."""
import numpy as np
import pytest

import dreamcurve_verify as audit


def test_reverse_route_checks_each_destination_not_just_final_cell():
    starts = np.array([[0, 35, 0]], np.int64)
    walk = np.array([[3]*5 + [1]*3], np.int8)
    route = np.tile(np.array([[3]*5 + [1]*3 + [0]*3 + [2]*5], np.int8), (1, 2))
    audit.reverse_route(starts, walk, route)
    # Interchange two return moves on both trips. The final cell stays the same.
    route[:, [8, 11, 24, 27]] = route[:, [11, 8, 27, 24]]
    with pytest.raises(ValueError, match="Reverse destinations"):
        audit.reverse_route(starts, walk, route)


def test_horizon_excludes_click_not_start_of_game_and_counts_recovered_boards():
    hit = np.array([2, 0, 0])
    scored = np.arange(1, 33) < np.where(hit, hit, 33)[:, None]
    correct = scored.copy()
    correct[1, 0] = False
    moved = np.zeros_like(scored)
    moved[1] = True
    result = audit.horizons(dict(hit=hit, scored=scored, exact=correct, moved=moved))
    first = result["1"]
    assert first["eligible"] == 3 and first["prefix"] == 2 and first["half_moved"] == 1
    second = result["2"]
    assert second["eligible"] == second["exact"] == 2
    assert second["prefix"] == second["clean_finishes"] == 1
    assert result["32"] == second


def test_issued_click_classification_uses_preceding_image_and_keeps_unreadable_cases():
    starts = np.array([[0, 4, 0]]*6, np.int64)
    decoded = np.zeros((6, 2, 3), np.int64)
    decoded[:, 0, :2] = [[1, 1], [2, 2], [2, 3], [3, 5], [-1, -1], [4, -2]]
    rows = dict(hit=np.array([2, 0]*3), actions=np.array([[3, 4]]*6), decoded=decoded)
    assert audit.click_counts(starts, rows) == dict(issued=6, true_positive=1, false_positive=1,
                                                   true_negative=1, false_negative=1,
                                                   unreadable_hit=1, unreadable_miss=1)
    rows["actions"][:, 0] = 4
    counts = audit.click_counts(starts, rows)
    assert counts["issued"] == 12 and counts["true_negative"] == 7


def test_paired_prefix_counts_keep_early_errors_after_recovery():
    old = np.ones((4, 32), bool)
    new = old.copy()
    old[:2, 0] = False
    new[[0, 2], 0] = False
    paired = audit.paired(old, new)
    assert paired["1"] == paired["32"] == dict(both=1, gained=1, lost=1, neither=1)


def test_ninety_percent_guide_requires_every_start_and_does_not_round_up():
    horizons = {"1": dict(eligible=288, prefix=260), "2": dict(eligible=288, prefix=259),
                "4": dict(eligible=280, prefix=272)}
    assert audit.guide(horizons, 288) == 1
    horizons["1"]["prefix"] = 259
    assert audit.guide(horizons, 288) == 0
