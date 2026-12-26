"""Task 00462. Pair identities, horizon censoring and live sequence boundaries."""
import numpy as np
import pytest

import eight_eval as probe
import eightlong_eval as ev


def test_longest_keeps_first_equal_run_and_uses_absolute_one_based_ticks():
    assert ev.longest(np.array([4, 1, 1, 3, 3, 4]), 1000) == dict(
        command="D", length=2, start=1002, end=1003)
    assert ev.longest(np.zeros(1000, np.int8)) == dict(command="U", length=1000, start=1, end=1000)
    with pytest.raises(ValueError, match="invalid choices"):
        ev.longest(np.array([4, 5]))


def test_longest_crosses_refresh_and_bin_boundaries():
    n = 2000
    a = np.full(n, 3, np.int8)
    a[:4] = [4, 2, 4, 4]
    hit = np.zeros(n, bool)
    hit[2] = True
    before = np.zeros((n, 3), np.uint8)
    after = before.copy()
    after[1, 0] = 1
    after[2, 1] = 2
    data = dict(before=before, after=after, actions=a, hit=hit)
    scores = dict(ticks=n, commands=dict(C=3), clicks=1, by_1000=[
        dict(through_tick=1000, ticks=1000, clicks=1, commands=dict(C=3)),
        dict(through_tick=2000, ticks=1000, clicks=0, commands=dict(C=0))])
    result = ev.details(data, scores)
    assert result["longest"] == dict(command="R", start=5, end=n, length=1996)
    assert result["last_hit"] == 3 and result["misses"] == 2
    assert result["still_cursor"] == n-1
    first, last = result["by_1000"]
    assert first["longest"]["length"] == 996
    assert first["last_hit"] == 3 and last["last_hit"] == 0
    assert last["longest"] == dict(command="R", start=1001, end=2000, length=1000)


def test_paired_counts_reject_mismatched_masks_and_exclude_unknowns():
    a = np.array([True, True, False, False, False])
    b = np.array([True, False, True, False, True])
    keep = np.array([True, True, True, True, False])
    assert ev.changes(a, b, keep) == dict(both=1, lost=1, rescued=1, neither=1)
    with pytest.raises(ValueError, match="Unmatched"):
        ev.changes(a, b, keep[:, None])


def test_paired_forecasts_separate_board_and_action_failures():
    data = dict(teacher=np.zeros((180, 8), np.int8), future=np.zeros((180, 8, 3), np.int16))
    data["teacher"][0, 1] = 4
    old = dict(hit=np.zeros(504, np.int16), starts=np.zeros((504, 3), np.int16),
               predicted=np.zeros((360, 8), np.int8), decoded=np.zeros((360, 8, 3), np.int16))
    new = {k: v.copy() for k, v in old.items()}
    old["hit"][180], new["hit"][181] = 2, 3
    old["decoded"][180, 0] = 1
    new["predicted"][181, 0] = 3
    new["decoded"][182, 1] = 1
    result = ev.paired(data, old, new)
    assert result["detour"]["clicks"] == dict(both=0, rescued=1, lost=1, neither=142)
    assert result["clear"]["first"]["lost"] == 0
    warm = result["warm"]
    assert warm["first"]["lost"] == 1
    assert warm["prefix"]["rescued"] == [1]+[0]*7
    assert warm["exact"]["lost"] == [0, 1]+[0]*6
    assert warm["prefix"]["lost"] == [0]+[1]*7
    assert warm["joint_prefix"]["lost"] == [1]+[2]*7
    assert sum(np.array(v) for v in warm["prefix"].values()).tolist() == [180]+[179]*7
    new["starts"][0, 0] += 1
    with pytest.raises(AssertionError):
        ev.paired(data, old, new)


def test_criteria_require_gains_and_allow_retaining_clicks():
    row = dict(clicks=145, horizons=dict(exact=[29], prefix=[29, 4], joint_prefix=[24, 4]))
    assert ev.criteria(row) == dict(warm_clicks=True, first_board_gain=False,
                                    second_prefix_gain=False, joint_prefix_gain=False)
    row["horizons"].update(exact=[31], prefix=[31, 5])
    assert ev.criteria(row) == dict(warm_clicks=True, first_board_gain=True,
                                    second_prefix_gain=True, joint_prefix_gain=False)


def test_rollout_keeps_detour_forecasts_separate_from_the_historical_rows():
    n = 504
    fixed = np.tile(np.array([0, 1, 6], np.int16), (n, 1))
    data = dict(starts=fixed, lights=np.full((n, 1, 8, 8), 225, np.uint8))
    history = np.zeros((n, 24, 64, 64), np.uint8)
    pixels = np.zeros((n, 8, 64, 64), np.uint8)
    pixels[probe.DETOUR, :, 4:12, 38:46] = 200
    pixels[probe.WARM, :, 4:12, 18:26] = 200
    rows = ev.games(data, history, lambda x: pixels)
    assert (history == 0).all()
    assert rows["forecast"].shape == (360, 8, 64, 64)
    assert (rows["predicted"][:180] == 0).all() and (rows["predicted"][180:] == 1).all()
    np.testing.assert_array_equal(rows["detour_forecast"], pixels[probe.DETOUR])
    assert (rows["actions"][probe.DETOUR, 0] == 3).all()
