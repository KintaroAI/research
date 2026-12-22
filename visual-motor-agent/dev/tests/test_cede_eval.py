"""Only a real handoff grants the reader a fourth, frozen option."""
import numpy as np
import pytest

import cede_eval as C


def test_base_access_at_actual_event_and_no_future_leak(tmp_path):
    ids = np.arange(C.vectors.PRIVATE, dtype=np.int64)
    frozen = np.zeros(C.vectors.WIDTH, np.float32)
    frozen[5] = -1
    values = np.zeros((3, len(ids)), np.float32)
    values[1, 2] = 5
    ticks = [0, 1, 2, 3]
    for arm in C.ARMS:
        path = tmp_path/arm
        path.mkdir()
        for tick in ticks:
            row = values.copy()
            if tick == 2 and arm == "Cede":
                row[1] = frozen[ids]
            np.savez(path/f"{tick}.npz", indices=ids, values=row)

    def save(arm, event, start):
        routes = {w+"_route": np.zeros((len(ticks), size), np.uint8) for w, size in C.ROWS.items()}
        routes["A_route"][start:] = 3
        np.savez(tmp_path/arm/"selection.npz", ticks=np.array(ticks, np.int64),
                 cede=np.array(event, bool), **routes)

    def read():
        return C.inventory(tmp_path, None, C.ARMS, ticks, frozen)

    save("Full", [0, 0, 0], 4)
    save("Cede", [0, 1, 0], 2)
    found, unique, records = read()
    np.testing.assert_array_equal(found, ids)
    assert len(unique) == 3
    frozen_name = C.veto.fingerprint(frozen[ids])
    for (arm, t), (names, key) in records.items():
        if arm == "Cede" and t >= 2:
            assert len(names) == 4 and names[3] == frozen_name
            assert (key["A"] == 3).all()
        else:
            assert len(names) == 3 and frozen_name not in names
    assert records["Cede", 2][0][1] == frozen_name
    assert records["Cede", 3][0][1] != frozen_name
    save("Cede", [0, 1, 0], 1)
    with pytest.raises(ValueError, match="slot"):
        read()
    save("Full", [1, 0, 0], 4)
    with pytest.raises(ValueError, match="cannot cede"):
        read()


@pytest.mark.parametrize("n", [3, 4])
def test_joint_and_breakout_paths_share_the_same_available_slots(n):
    truth = {k: np.full((896, 16), i, np.uint8) for i, k in enumerate("ADE")}
    slots = []
    for i in range(n):
        slot = {w: (np.full(896, n-i), t if i == n-1 else truth["A"]) for w, t in truth.items()}
        slot["Discs"] = np.zeros(1024), np.tile([2, 1], (1024, 1))
        detections = np.zeros((1024, 2, 3), bool)
        detections[:, :, 0] = True
        detections[:, :, 1 if i == n-1 else 2] = True
        slot["Breakout"] = np.full(1024, n-i), detections
        slots.append(slot)
    key = {w: np.zeros(size, np.uint8) for w, size in C.ROWS.items()}
    key["Breakout"][::2] = n-1
    key["E"][:] = n-1
    copy = dict(ball=dict(n=1024, hits=5, misses=2), paddle=dict(n=1024, hits=3, misses=4))
    rows = C.table(slots, key, truth, copy)
    assert tuple(rows) == ("Key", "Auto", *C.veto.methods(n), "Copy")
    assert rows["Copy"] == copy
    assert rows["Key"]["pct"]["E"] == 100 and rows["Key"]["pct"]["DE"] == 0
    assert rows["Key"]["ball"] == dict(n=1024, hits=512, misses=512)
    assert rows["Key"]["choice"]["Breakout"] == [512]+[0]*(n-2)+[512]
    assert rows["Auto"]["choice"]["Breakout"] == [0]*(n-1)+[1024]
    assert rows["Auto"]["both"] == 14336 and rows["Auto"]["pct"]["joint"] == 100
    assert rows["Auto"]["paddle"]["hits"] == rows[C.veto.methods(n)[-1]]["paddle"]["hits"] == 1024
    assert rows["First"]["paddle"]["misses"] == 1024


def test_breakout_reader_checks_the_eighth_forecast(monkeypatch):
    monkeypatch.setattr(C.letters, "unpack", lambda data: {})
    monkeypatch.setattr(C.veto, "detect", lambda pixels: pixels[0, 0, 0])
    arrays = dict(Breakout_loss=np.ones((1024, 2), np.float32),
                  Breakout_pixels=np.zeros((1024, 64, 64), np.uint8),
                  Breakout_sample=np.zeros((1, 8, 64, 64), np.uint8))
    arrays["Breakout_pixels"][0, 0, 0] = 9
    with pytest.raises(AssertionError):
        C.unpack(arrays)
    arrays["Breakout_sample"][0, 7, 0, 0] = 9
    loss, value = C.unpack(arrays)["Breakout"]
    assert (loss == 2).all() and value == 9
