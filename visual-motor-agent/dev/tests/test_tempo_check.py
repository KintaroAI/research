import numpy as np
import pytest

import tempo_check as T


def test_fixed_and_jittered_pairs():
    d, a = T.clocks()
    assert d.shape == (29, 112, 10) and a.shape == (29, 112)
    assert (a < d[:, :, 0]).all()
    assert set(d[-7:].ravel()) == {5, 7, 9}
    for i, length in ((1, 7), (8, 6), (14, 8)):
        assert (d[i:i+length] == length).all()
        assert (a[i:i+length] == np.arange(length)[:, None]).all()
    grids = np.stack([np.arange(16), np.arange(15, -1, -1)]).astype(np.uint8)
    durations = np.array([[5, 9, 7, 5, 9, 5, 7, 7, 5, 9]], np.uint8)
    frames = T.paired(grids, durations, np.array([4]))
    for x in frames:
        changes = np.flatnonzero((x[1:] != x[:-1]).any((1, 2)))+1
        np.testing.assert_array_equal(changes, [1, 10, 17, 22, 31, 36])
    with pytest.raises(ValueError):
        T.paired(grids, durations, np.array([5]))
    with pytest.raises(ValueError):
        T.paired(grids, durations[:, :3], np.array([4]))


def test_strict_threshold_and_majority():
    loss = np.full((2, 7, 2), .25, np.float32)
    loss[0, :3, 0] *= 2
    loss[1, 3:, 1] *= 2
    flags = T.marks(loss, .5)
    assert flags.shape == (8, 2)
    np.testing.assert_array_equal(flags[:7, 0], np.arange(7) < 3)
    np.testing.assert_array_equal(flags[:7, 1], np.arange(7) >= 3)
    np.testing.assert_array_equal(flags[7], [False, True])


def test_single_mapping_within_world_thresholds_and_streak():
    labels = np.repeat(np.arange(3), 112)
    ids = (labels+2) % 3
    reads = {w: np.full(n, (i+2) % 3) for i, (w, n) in enumerate(zip(T.S.WORLDS, T.S.SIZES))}
    ids[111:113] = 1
    reads["A"][852:] = 0
    assert T.assess(labels, ids, reads) == dict(mapping=[2, 0, 1], correct=[111, 111, 112],
                                                longest=2, open=[852, 896, 1024], passed=True)
    reads["A"][851] = 0
    assert not T.assess(labels, ids, reads)["passed"]
    reads["A"][851] = 2
    ids[0] = 0
    assert not T.assess(labels, ids, reads)["passed"]
    ids[0] = 2
    ids[113] = 1
    assert T.assess(labels, ids, reads)["longest"] == 3


def test_requires_both_gains_and_familiar_and_transfer_passes():
    def row(errors):
        return dict(correct=[112-errors, 112, 112], passed=errors < 2)

    results = [[[row(0) for _ in T.METHODS] for _ in range(6)] for _ in range(29)]
    assert not T.decision(results)["advance"]
    for order in results[8]:
        order[7] = row(2)
        order[1] = row(4)
        order[6] = row(4)
    assert T.decision(results)["advance"]
    assert T.decision(results)["passes"]["Seven"] == [48, 120]
    for j in (1, 6):
        results[8][0][j] = row(3)
        assert not T.decision(results)["advance"]
        results[8][0][j] = row(4)
    results[7][0][7] = row(2)
    assert not T.decision(results)["advance"]
    results[7][0][7] = row(0)
    results[9][0][7] = row(2)
    results[9][0][1] = results[9][0][6] = row(4)
    assert not T.decision(results)["advance"]
