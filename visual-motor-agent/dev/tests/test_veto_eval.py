"""Task 00335. Reuse exact functions while keeping every reader and slot distinct."""
import hashlib

import numpy as np
import pytest

import veto_eval as V


def test_inventory_deduplicates_values_but_not_choices(tmp_path):
    ids = np.arange(V.vectors.PRIVATE, dtype=np.int64)
    values = np.zeros((4, len(ids)), np.float32)
    values[1, 0] = 1.
    routes = {w+"_route": np.zeros((2, size), np.uint8) for w, size in V.ROWS.items()}
    routes["D_route"][1] = 3
    for t in (0, 500):
        np.savez(tmp_path/f"{t}.npz", indices=ids, values=values, steps=np.full(4, 900480+t))

    def selection():
        np.savez(tmp_path/"selection.npz", ticks=np.array([0, 500], np.int64), **routes)

    selection()
    indices, unique, records = V.inventory(tmp_path)
    np.testing.assert_array_equal(indices, ids)
    assert len(unique) == 2
    assert records[0][0] == records[500][0]
    assert records[0][0][3] == hashlib.sha256(values[0].tobytes()).hexdigest()
    assert (records[0][1]["D"] == 0).all() and (records[500][1]["D"] == 3).all()
    routes["D_route"][1, 0] = 4
    selection()
    with pytest.raises(ValueError, match="slot"):
        V.inventory(tmp_path)
    routes["D_route"][1, 0] = 3
    selection()
    np.savez(tmp_path/"500.npz", indices=ids+1, values=values)
    with pytest.raises(AssertionError):
        V.inventory(tmp_path)


@pytest.mark.parametrize("n", [3, 4, 7])
def test_forced_visual_and_suffix_per_history(n):
    # D disagrees in half the cells. Only the last slot predicts D at every position.
    a = np.zeros((896, 16), np.uint8)
    d = a.copy()
    d[:, 8:] = 1
    slots = []
    for i in range(n):
        evidence = np.zeros(896, np.float32)
        court = np.zeros((1024, 2, 3), bool)
        court[:, :, 0] = True
        court[:, 0, 1 if i == n-1 else 2] = True
        court[:, 1, 1] = True
        slots.append(dict(A=(evidence, a), D=(evidence, d if i == n-1 else a),
                          Discs=(np.ones(1024), np.tile([2, 1], (1024, 1))),
                          Breakout=(np.full(1024, -i, float)+n, court)))
    key = {w: np.zeros(size, np.uint8) for w, size in V.ROWS.items()}
    key["D"][::2] = n-1
    key["Breakout"][::2] = n-1
    copy = dict(ball=dict(n=1024, hits=5, misses=2), paddle=dict(n=1024, hits=3, misses=4))
    rows = V.table(slots, key, dict(A=a, D=d), copy)
    assert tuple(rows) == ("Key", "Auto", *V.methods(n), "Copy")
    assert rows["Copy"] == copy
    assert rows["Key"]["pct"] == dict(A=100., D=75., Discs=100., poison=50., joint=50.)
    assert rows["Key"]["ball"] == dict(n=1024, hits=512, misses=512)
    assert rows["Key"]["choice"]["D"] == [448]+[0]*(n-2)+[448]
    assert rows["Auto"]["choice"]["D"] == [896]+[0]*(n-1)
    assert rows["Auto"]["choice"]["Breakout"] == [0]*(n-1)+[1024]
    assert rows["Auto"]["ball"]["hits"] == 1024
    assert rows["First"]["pct"]["joint"] == 0.
    assert rows[V.methods(n)[-1]]["pct"]["joint"] == 100.
    if n == 4:
        assert rows["Fourth"]["ball"] == rows["Auto"]["ball"]


def test_reader_rejects_an_inconsistent_horizon_or_invalid_loss():
    arrays = dict(A_loss=np.zeros((896, 2), np.float32),
                  A_pixels=np.zeros((896, 64, 64), np.uint8),
                  A_sample=np.zeros((2, 8, 64, 64), np.uint8))
    arrays["A_sample"][1, 6] = 1
    with pytest.raises(AssertionError):
        V.unpack(arrays)
    arrays["A_loss"][0, 0] = np.nan
    with pytest.raises(ValueError, match="loss"):
        V.unpack(arrays)
