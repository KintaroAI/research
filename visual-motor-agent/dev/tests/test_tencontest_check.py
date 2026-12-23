"""CPU tests for independent admission, causality, sample and state checks."""
import hashlib
import json

import numpy as np
import pytest

import tencontest_check as C


def test_calibration_and_ties():
    target = np.zeros((8, 64, 64), np.uint8)
    log = dict(pixels=np.full((10, *target.shape), .5, np.float32),
               errors=np.full(10, .25, np.float32), active=np.array([0, 1], np.uint8))
    assert C.calibration(log, target).tolist() == [0, 1]
    log["pixels"][4, 0] = 0
    with pytest.raises(AssertionError):
        C.calibration(log, target)
    assert C.verdict([8, 6, 0], [1, 1, 1]) == [6, 8]
    assert C.verdict([8, 6, 0], [1, 2, 1]) == [8, 0]
    assert C.verdict([8, 6, 0], [1, 1, 0]) == [0, 6]


def test_queue_exhausts_without_replacement():
    first = np.array([6, 8], np.uint8)
    candidates = [0, 9, 4, 1, 5, 7, 2, 3, 9]
    rows = dict(origin=np.arange(40, 169, 16, dtype=np.int64),
                ids=np.array([[6, 8, k] for k in candidates], np.uint8),
                errors=np.full((9, 3), .25, np.float32),
                mean=np.full(9, .25, np.float32), after=np.tile(first, (9, 1)))
    assert C.contests(rows, first, 176)[2:] == (0, 0)
    rows["ids"][2, 2] = 9
    with pytest.raises(ValueError, match="entrants"):
        C.contests(rows, first, 176)


def test_admission_reshuffles_but_rank_change_does_not():
    first = np.array([6, 8], np.uint8)
    rows = dict(origin=np.array([40, 56, 72], np.int64),
                ids=np.array([[6, 8, 0], [0, 6, 9], [6, 0, 1]], np.uint8),
                errors=np.array([[.1, .2, 0], [.2, .1, .3], [.1, .2, 0]], np.float32),
                mean=np.full(3, .1, np.float32),
                after=np.array([[0, 6], [6, 0], [1, 6]], np.uint8),
                writes=np.repeat(np.array([[6, 8], [0, 6], [6, 0]], np.uint8),
                                 [17, 16, 16], axis=0),
                losses=np.zeros((49, 2, 2), np.float32))
    times, pairs, admitted, reversed_only = C.contests(rows, first, 80)
    assert times.tolist() == [48, 64, 80] and (admitted, reversed_only) == (2, 1)
    assert 1 not in C.assignments(rows, times, pairs, 80)
    rows["writes"][48-32] = [0, 6]
    with pytest.raises(AssertionError):
        C.assignments(rows, times, pairs, 80)
    rows["after"][-1] = [6, 0]
    with pytest.raises(ValueError, match="verdict"):
        C.contests(rows, first, 80)
    rows["mean"][0] = .4
    with pytest.raises(ValueError, match="Impossible"):
        C.contests(rows, first, 80)


def test_sample_bounds_all_three_and_their_incumbent_average():
    tape = np.zeros((48, 64, 64), np.uint8)
    tape[40:] = 100
    sample = dict(pixels=np.full((1, 3, 8, 64, 64), 100, np.uint8),
                  indices=np.array([0], np.int64))
    sample["pixels"][0, 0] = 90
    sample["pixels"][0, 1] = 110
    scores = dict(origin=np.array([40]), errors=np.square(np.array([[10, 10, .5]])/255),
                  mean=np.array([0.]))
    assert C.sample_costs(sample, scores, tape) == 1
    scores["mean"][0] = .0001
    with pytest.raises(ValueError, match="forecast"):
        C.sample_costs(sample, scores, tape)
    scores["mean"][0] = 0
    sample["pixels"][0, 2] = 102
    with pytest.raises(ValueError, match="forecast"):
        C.sample_costs(sample, scores, tape)


def test_missed_clock_or_changed_idle_state(tmp_path):
    def save(kind, data):
        digest = hashlib.sha256(data).hexdigest()
        np.save(tmp_path/kind/(digest+".npy"), data)
        return digest

    for name in ("weights", "moments"):
        (tmp_path/name).mkdir()
    times = np.array([48, 64])
    pairs = np.array([[0, 1], [0, 2], [4, 0]], np.uint8)
    writes = np.repeat(pairs, [17, 16, 0], axis=0)
    for t, active, clocks in [(0, [], [0]*10), (48, [0, 2], [17, 17]+[0]*8),
                              (64, [4, 0], [33, 17, 16]+[0]*7)]:
        weights = [save("weights", np.full(5, i*100+c, np.float32)) for i, c in enumerate(clocks)]
        moments = None if t == 48 else [
            save("moments", np.full((2, 5), c, np.float32)) for c in clocks]
        state = dict(weights=weights, moments=moments, steps=clocks, active=active)
        (tmp_path/f"state_{t}.json").write_text(json.dumps(state))

    def check():
        return C.checkpoints(tmp_path, times, pairs, writes, (0, 48, 64), 5, (0, 64))

    assert check() == ({"weights": 14, "moments": 4}, {"weights": 16, "moments": 7})
    final = tmp_path/"state_64.json"
    original = final.read_text()
    for key, row, value, reason in (("steps", 1, 16, "clocks"), ("active", 0, 2, "pair"),
                                    ("weights", 3, weights[4], "weights change")):
        altered = json.loads(original)
        altered[key][row] = value
        final.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match=reason):
            check()
    final.write_text(original)
    np.save(tmp_path/"moments"/(moments[0]+".npy"), np.ones((2, 5), np.float32))
    with pytest.raises(ValueError, match="Altered"):
        check()
