"""Task 00328. Test paired page order, circular boundaries and retimed selection."""
import numpy as np
import pytest

import drift_check as C
import retime_check as R


def test_jitter_keeps_every_page_and_all_motion_frames():
    phase = np.arange(16, dtype=np.uint8) % 7
    widths, idx = C.offsets(phase)
    assert widths.shape == (16, 358) and widths.dtype == np.int64
    np.testing.assert_array_equal(widths[:, [0, 1, -2, -1]], 7)
    for i in range(16):
        triples = widths[i, 2:-2].reshape(-1, 3)
        np.testing.assert_array_equal(np.sort(triples, axis=1), np.tile([5, 7, 9], (118, 1)))
        clock = idx[3000*i:3000*i+3000]-3000*i
        pages = np.repeat(np.arange(358), widths[i])[int(phase[i]):int(phase[i])+2500]
        np.testing.assert_array_equal((clock[:2500]+phase[i])//7, pages)
        np.testing.assert_array_equal(clock[2500:], np.arange(2500, 3000))


def test_reused_views_match_explicit_circular_histories():
    frames = np.repeat(np.arange(10), [5, 7, 9, 7, 5, 9, 7, 6, 3, 8]).astype(np.uint8)[:, None, None]
    n = len(frames)
    ids, unique = C.representatives(frames)
    histories = frames[(np.arange(n)[:, None]+np.arange(38)) % n]
    _, eligible, source = R.exposures(histories)
    np.testing.assert_array_equal(eligible, ids >= 0)
    assert eligible.any() and not eligible.all() and len(unique) < eligible.sum()
    ix = np.flatnonzero(eligible)
    np.testing.assert_array_equal(unique[ids[ix]], (source[ix]+ix[:, None]) % n)
    assert any((np.diff(row) < 0).any() for row in unique)
    assert ids.dtype == np.int32 and unique.dtype == np.int64
    ids, unique = C.representatives(np.zeros((38, 1, 1), np.uint8))
    assert (ids == -1).all() and unique.shape == (0, 5)


def test_live_ignores_first_six_frames_and_adjustments_use_only_eligible_windows():
    n, start = 60, 57
    ids = np.full(n, -1, np.int32)
    ids[[57, 1]] = [1, 0]
    real = np.zeros(n, bool)
    real[7] = True
    retimed = np.array([False, True])
    live, probe, aligned = C.signals(start, ids, real, retimed)
    np.testing.assert_array_equal(live[0], (start+6+np.arange(n-37)) % n)
    np.testing.assert_array_equal(np.flatnonzero(live[1]), [4])
    np.testing.assert_array_equal(probe[0], live[0])
    np.testing.assert_array_equal(np.flatnonzero(probe[1]), [0])
    np.testing.assert_array_equal(probe[1], aligned[1])
    np.testing.assert_array_equal(np.flatnonzero(aligned[0] != live[0]), [0, 4])
    table = C.KeyTable(np.arange(n)[:, None], np.array([[100], [101]]))
    assert table[aligned[0][0]] == 101 and table[aligned[0][4]] == 100
    assert table[aligned[0][-1]] == (start-32) % n


def test_pure38_uses_the_fixed_permutation_and_all_38_labels():
    labels = np.repeat(np.arange(3), [50, 36, 42])
    mapping = [1, 2, 0]
    choices = np.asarray(mapping)[labels[37:]]
    choices[0] = mapping[2]
    # This is pure under the 32-frame rule but still mixed under 38.
    choices[86+31-37] = mapping[0]
    assert C.full_window(labels, choices, mapping) == [[12, 0, 1], [0, 0, 0], [0, 0, 5]]


def test_half_cost_both_clocks_and_preference():
    def row(errors):
        return dict(pure=[[100, errors, 0], [0, 100, 0], [0, 0, 100]], passed=True)

    suites = {clock: [dict(Live=row(4), Probe=row(2), Aligned=row(1)) for _ in C.STARTS]
              for clock in C.CLOCKS}
    assert C.decision(suites)["preferred"] == "Probe"
    suites["Regular"][0]["Probe"]["passed"] = False
    assert C.decision(suites)["preferred"] == "Aligned"
    suites["Jitter"][2]["Aligned"] = row(5)
    assert C.decision(suites)["preferred"] is None
    for clock in C.CLOCKS:
        for run in suites[clock]:
            for k in C.METHODS:
                run[k] = row(0)
    assert not any(C.decision(suites)["advance"].values())
    suites["Jitter"].pop()
    with pytest.raises(ValueError):
        C.decision(suites)
