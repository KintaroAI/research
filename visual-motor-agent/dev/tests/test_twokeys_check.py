"""Task 00344. Preserve split precision, eligibility and causal visit accounting."""
import numpy as np
import pytest

import twokeys_check as C


def test_second_prototype_breaks_training_even_for_same_destination():
    prefix = np.zeros(31, np.uint8)
    chosen = np.array([0]+[2]*32+[255]+[0]*31, np.uint8)
    raw, writes, changed = C.schedule(prefix, chosen)
    np.testing.assert_array_equal(np.flatnonzero(writes < 3), [0, 32])
    assert changed == 31 and writes[0] == writes[32] == 2
    assert raw[0] == 0 and raw[32] == 2
    np.testing.assert_array_equal(C.remap(np.array([0, 1, 2, 3, 255], np.uint8)), [2, 1, 2, 0, 255])


def test_split_requires_reconstructible_pooled_state():
    prior = dict(sums=np.arange(6, dtype=float).reshape(1, 3, 2),
                 counts=np.array([[1, 3, 2]]), high=np.array([[0, 3, 0]]))
    pooled = dict(retire=0, survivor=2)
    control = dict(chosen=np.full(31, 3, np.uint8))
    for k, x in prior.items():
        original = x[0]
        new = original[1]*5
        pooled[k] = np.stack([new, original[1], original[0]+original[2]])[None]
        control[k] = np.stack([*original, new])[None]
    old = dict(Three=pooled, Four=control)
    split = C.opening(prior, old)
    assert split["sums"].dtype == np.float32 and split["counts"].dtype == np.int64
    np.testing.assert_array_equal(split["sums"], control["sums"].astype(np.float32))
    pooled["high"][0, 2] += 1
    with pytest.raises(AssertionError):
        C.opening(prior, old)


def test_distinct_centers_can_read_from_one_predictor():
    record = dict(sums=np.eye(4, dtype=np.float32)[None])
    keys = {w: np.eye(4) for w in C.Y.WORLDS}
    C.classify(keys, record)
    for w in C.Y.WORLDS:
        np.testing.assert_array_equal(record["raw_"+w+"_route"][0], [0, 1, 2, 3])
        np.testing.assert_array_equal(record[w+"_route"][0], [2, 1, 2, 0])


def test_visit_score_uses_pure_updates_confirmed_before_leaving():
    labels = np.repeat(np.arange(4), 1000)
    raw = np.repeat([0, 2, 1, 3], 1000).astype(np.uint8)
    writes = C.MAPPING[raw]
    # The initial 32 examples would only become committed during the next visit.
    writes[:968] = 3
    raw[:968] = 4
    report = C.visits(labels, raw, writes)
    assert report[0]["committed"] == 32 and report[0]["by_end"] == 0
    assert report[1]["world"] == "Discs" and report[1]["by_end"] > 0
    assert report[2]["world"] == "D" and report[2]["by_end"] > 0


def test_6k_gate_requires_motion_as_well_as_letters():
    ticks = C.R.SAVES[:6]
    pct = dict(A=85, D=80, E=80, joint=60, Discs=45)
    states = dict.fromkeys(ticks, (np.zeros((3, 2)), None, np.zeros(3, int)))
    labels = np.repeat([0, 1, 2, 3, 0, 1], 1000)
    raw = np.repeat([0, 2, 1, 3, 0, 2], 1000).astype(np.uint8)
    writes = C.MAPPING[raw]
    for food in (44.99, 45):
        rows = {str(t): {"Key": {"pct": pct.copy()}} for t in ticks}
        rows["6000"]["Key"]["pct"]["Discs"] = food
        report = C.summarize(rows, states, {"chosen": raw}, raw, writes, labels, ticks, {})
        assert report["proceed"] == (food == 45)
        assert report["familiar"] and not report["advance"]
