"""Task 470. Strict cursor identity, forced location, command brightness and paired changes."""
import numpy as np
import pytest

import cursorblock_world as world
from wancursor import enlarge
import wancursor_scores as scores
import wanboard_scores


def images():
    frames = np.stack([world.draw(c, 35, 19) for c in (0, 5, 1, 35)])[None]
    frames[..., 4:12, 8:16] = 225
    return frames, np.zeros((1, 4), np.int8)


def test_matching_templates_keep_all_cells_including_bottom_row_overlap():
    original, actions = images()
    bigger = enlarge(original)
    arrays, table = scores.score(dict(original=original, small=original, enlarged=bigger,
                                     large=bigger, actions=actions))
    np.testing.assert_array_equal(arrays["overlap"], [[False, False, False, True]])
    for name in ("small", "large"):
        np.testing.assert_array_equal(arrays[name+"_peak"], [[0, 5, 1, 35]])
        assert arrays[name+"_joint"].all()
        assert table[name]["tail"]["all_joint"] == 1
        assert table[name]["overlap"]["cursor"] == 1
        assert table[name]["separate"]["cursor"] == 3
        assert table[name]["refresh"]["mae"] is None
    ring = scores.book(True)[2] == 246
    assert (scores.book(True)[3][ring] == 246).all()
    assert (scores.book(True)[1] == 168).sum() == 33
    assert (scores.book(False)[1] == 168).sum() == 9
    assert np.all(bigger[original == 246] == 246)


@pytest.mark.parametrize("large", [False, True])
def test_faint_cross_can_win_forced_location_without_being_readable(large):
    original, actions = images()
    truth = scores.read(original, False)[0]
    test = enlarge(original) if large else original
    test = test.copy()
    test[test == 168] = 90
    _, peak, masks = scores.measure(test, truth, actions, large)
    assert masks["missing"].all()
    assert not masks["cursor"].any()
    assert peak[0, 0] == 0 and masks["forced"][0, 0]


def test_duplicate_wrong_and_ambiguous_tiles_fail_separately():
    original, actions = images()
    truth = scores.read(original, False)[0]
    test = original.copy()
    cross = test[0, 0, 17:24, 9:16].copy()
    test[0, 0, 17:24, 17:24] = cross
    test[0, 1, 17:24, 49:56] = 37
    test[0, 1, 17:24, 9:16] = cross
    test[0, 2, 17:24, 17:24] = 37
    # Equal errors for ring and background on one otherwise empty tile.
    ring = (scores.book(False)[2] == 246).reshape(7, 7)
    test[0, 3, 17:24, 9:16][ring] = [141, 142]*(ring.sum()//2)
    labels, peak, masks = scores.measure(test, truth, actions, False)
    assert peak[0, 0] == -1 and not masks["forced"][0, 0]
    assert labels[0, 3, 0] == 5
    assert not masks["cursor"].any() and not masks["board"].any()
    for i, kind in enumerate(("multiple", "displaced", "missing", "tied")):
        np.testing.assert_array_equal(masks[kind], np.arange(4)[None] == i)
    baseline = wanboard_scores.measurements(test, original, actions)[0]
    for key, actual in baseline.items():
        np.testing.assert_array_equal(masks[key], actual)


def test_command_ties_threshold_and_paired_overlap_losses():
    original, actions = images()
    larger = enlarge(original)
    small, large = original.copy(), larger.copy()
    small[0, :2, 4:12, 8:16] = 114
    small[0, 0, 4, 8] += 24
    small[0, 1, 4, 8] += 23
    small[0, 2, 4:12, 18:26] = 225
    large[0, 3, 4:12, 8:16] = 48
    arrays, table = scores.score(dict(original=original, small=small, enlarged=larger,
                                     large=large, actions=actions))
    np.testing.assert_array_equal(arrays["small_winner"], [[True, True, False, True]])
    np.testing.assert_array_equal(arrays["small_command"], [[True, False, False, True]])
    assert table["paired"]["tail"]["joint"] == dict(both=1, gained=2, lost=1, neither=0)
    assert table["paired"]["tail"]["all_joint"]["neither"] == 1
    assert table["paired"]["overlap"]["joint"]["lost"] == 1
    assert table["paired"]["separate"]["joint"]["gained"] == 2
