"""Small synthetic tests for the independent centering audit."""
import numpy as np
import pytest

import recenter_check as check


def test_membership_and_order(monkeypatch):
    universe = np.array([(a, b) for a in range(36) for b in range(36) if a != b], np.int16)
    classes = check.M.labels(universe)
    eligible = np.vstack([universe[classes == i][:57] for i in range(4)])
    pool = sorted(set(map(tuple, universe))-set(map(tuple, eligible)))
    held = np.array(pool[:180], np.int16)
    monkeypatch.setattr(check.C, "trials", lambda: (held, eligible))
    rng = np.random.default_rng(42701)
    excluded = np.vstack([held, *[rng.permutation(block) for block in np.split(eligible, 4)]])
    cal = np.array(pool[180:], np.int16)
    check.layouts(excluded, cal)
    cal[0] = held[-1]
    with pytest.raises(AssertionError):
        check.layouts(excluded, cal)


def test_projected_score_offsets_and_taught_identity():
    rng = np.random.default_rng(4)
    taught = rng.normal(size=(11, 7)).astype(np.float32)
    x = rng.normal(size=(5, 7)).astype(np.float32)
    w = rng.normal(size=(8, 4))
    for current in (taught, taught+np.float32(0.2)):
        mean = current.mean(axis=0, dtype=np.float64)
        shift = taught.mean(axis=0, dtype=np.float64)-mean
        scores = (x+shift)@w[:-1]+w[-1]
        saved = dict(mean=mean, shift=shift, offset=shift@w[:-1], scores=scores,
                     pred=scores.argmax(axis=1).astype(np.uint8))
        args = (taught, current, x, w, saved, current is taught)
        check.correction(*args)
        if current is taught:
            saved["shift"][0] = 1.e-13
            with pytest.raises(ValueError):
                check.correction(*args)
            saved["shift"][0] = 0
        for key in saved:
            saved[key].flat[0] += 1
            with pytest.raises(AssertionError):
                check.correction(*args)
            saved[key].flat[0] -= 1


def test_material_and_strong_boundaries_and_paired_changes():
    pairs = np.repeat(np.array([[6, 0], [0, 6], [1, 0], [0, 1]], np.int16), [15, 15, 75, 75], 0)
    y = check.M.labels(pairs)
    native = np.full(180, 4, np.uint8)
    locked = y.copy()
    centered = y.copy()
    refit = y.copy()
    # Six vertical gains weigh as much as 30 horizontal gains. Offset one
    # additional gain with one loss, leaving the material threshold exact.
    locked[:6] = 1
    locked[30:90] = 3
    centered[31:91] = 3
    refit[30:60] = 3

    def read():
        return check.recount(pairs, y, native, locked, centered, refit, 2)

    result = read()
    assert result["gained"] == 7 and result["lost"] == 1
    assert result["native"]["correct"] == 0 and result["centered"]["balanced"] == 80
    assert result["material"] and result["strong"]
    refit[30] = 2
    assert read()["material"] and not read()["strong"]
    locked[30] = 2
    assert not read()["material"] and not read()["strong"]
