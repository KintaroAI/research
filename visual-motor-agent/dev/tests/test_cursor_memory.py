"""CPU fixtures for the visual memory selector. No paired checkpoint or reserved probe needed."""
import numpy as np
import pytest

import cursor_memory as cm
import cursor_memory_verify as audit
import mazecursor


def synthetic():
    return np.random.default_rng(1).normal(size=(2, 2, 2, 16, 1024)).astype(np.float32)


@pytest.mark.parametrize("name", cm.ARMS)
def test_bytes_and_averages(tmp_path, name):
    x = synthetic()
    ix, z = cm.bank(x, name)
    file = tmp_path / "record"
    cm.serialize(file, ix, z)
    slots = cm.ARMS[name]
    assert file.stat().st_size == 8*(16 + slots*4096)
    address, restored = cm.restore(file, slots, count=len(x))
    np.testing.assert_array_equal(ix, address)
    np.testing.assert_array_equal(z, restored)
    for grid, choice, values in zip(x.reshape(-1, 16, cm.DIM), ix.reshape(-1, 16),
                                    z.reshape(-1, slots, cm.DIM), strict=True):
        if name != "Random":
            assert audit.allocation(name, grid) == choice.tolist()
        for slot, answer in enumerate(values):
            np.testing.assert_array_equal(answer, grid[choice == slot].mean(0, dtype=float).astype("f4"))
    with file.open("r+b") as f:
        f.write(b"\xff")
    with pytest.raises(ValueError):
        cm.restore(file, slots, count=len(x))


def test_paired_random_and_tie_break():
    x = np.zeros_like(synthetic())
    for arm, times in (("Fixed", [0,1,8,9]), ("Adaptive", [0,1,2,3])):
        indices = cm.assignment(x, arm)
        np.testing.assert_array_equal(np.flatnonzero(indices[0, 0, 0] >= 2), times)
    random = cm.assignment(x, "Random")
    assert (random[:, :1, :1] == random).all()
    assert (random == cm.assignment(synthetic(), "Random")).all()


def test_crowding():
    x = np.zeros_like(synthetic())
    for i, t in enumerate((1, 2, 5, 6)):
        x[..., t, i] = 1
    adaptive, z = cm.bank(x, "Adaptive")
    fixed, _ = cm.bank(x, "Fixed")
    assert not z[..., :2, :].any()
    assert np.sum(adaptive[0, 0, 0, :8] >= 2) == 4
    assert np.sum(fixed[0, 0, 0, :8] >= 2) == 2


def test_read_only_scored_times():
    ix = np.broadcast_to(np.arange(16), (2, 2, 2, 16))
    codes = np.broadcast_to(np.arange(64), (2, 2, 2, 64)).copy()
    codes[:, :, 0] += 4
    codes[:, :, 1] += 1
    kept = cm.unpack(codes.reshape(2, 2, 2, 16, 4, 1), ix)
    assert kept.shape == (2, 2, 2, 56, 1)
    assert (kept[..., 0] == np.arange(8, 64)).all()


def test_lamp_tie_and_overlap():
    states = [(13, 13, 2), (13, 14, 2), (12, 14, 2), (12, 12, 2)]
    frames = np.array([mazecursor.frame(s, a, np.full((8, 8), 225, np.uint8))
                       for a, s in enumerate(states)])
    frames[0, 4:12, 18:26] = 225
    result = cm.read_frames(frames.copy())
    np.testing.assert_array_equal(result[:, :3], states)
    np.testing.assert_array_equal(result[:, 3], [-1, 1, 2, 3])
    repeated = np.tile(frames, (24, 1, 1, 1))
    np.testing.assert_array_equal(audit.observations(repeated)[0], result)


def test_score_uses_all_four_histories():
    gold = np.zeros((288, 2, 56, 4), np.int64)
    gold[..., 1] = 8
    gold[..., 3] = 4
    gold[:, 0, 12:16, 3] = 1
    gold[:, 0, 13:15, 0] = 6
    gold[:, 1, 32:36, 3] = 2
    actual = np.repeat(gold[:, :, None], 2, axis=2)
    actual[0, 1, 1, 32, 3] = -1
    ix = np.broadcast_to(np.arange(16), (288, 2, 2, 16))
    stats = cm.summarize(gold, actual, ix)
    assert stats["crowded"]["complete"] == [143, 144]
    assert stats["spread"]["complete"] == [144, 144]
    assert stats == audit.recount(gold, actual, ix)
    other = cm.summarize(gold, actual[:, ::-1], ix)
    assert other["crowded"]["complete"] == [0,144]
    assert other["spread"]["complete"] == [0,144]


def test_decision_cutoffs():
    def row(a, b):
        return dict(crowded=dict(complete=[a, 144]), spread=dict(complete=[b, 144]))
    trials = dict(Fixed=row(87,123), Time=row(86,122), Random=row(85,121), Adaptive=row(116,116))
    assert cm.decision(trials) == "success"
    trials["Adaptive"] = row(115,116)
    assert cm.decision(trials) == "inconclusive"
    trials["Adaptive"] = row(87,115)
    assert cm.decision(trials) == "negative"
    trials["Fixed"] = trials["Adaptive"] = row(144,144)
    assert cm.decision(trials) == "inconclusive"


def test_viewer_uses_only_stored_examples():
    import cursor_memory_media as pages
    n = len(cm.EXAMPLES)
    frame = np.zeros((n, 2, 2, 56, 64, 64), "u1")
    frame[:, :, :, :4, 4:12, 8:16] = 225
    trace = np.zeros((n, 2, 2, 56, 4), int)
    trace[..., 3] = 4
    trace[:, :, :, :4, 3] = 0
    trace[:, :, :, 1:3, 0] = 6
    trace[:, :, :, 8:12, 3] = 1
    values = dict(crowded=dict(complete=[129,144]), spread=dict(complete=[114,144]))
    sample = dict(frame={k:frame for k in pages.NAMES}, trace={k:trace for k in pages.NAMES},
                  maps={k:np.tile(np.arange(16) % slots, (n, 2, 2, 1)) for k, slots in cm.ARMS.items()},
                  scores={k:values for k in cm.ARMS})
    assert pages.event(sample, 0, 0, 0, 1) == "Legal move"
    assert pages.event(sample, 0, 0, 0, 9) == "Wall contact"
    assert pages.event(sample, 0, 0, 0, 15) == "Idle click"
    assert pages.scene(sample, 0, 0, 0, 1).image.size == (1280, 720)
    assert pages.chart(sample).image.width == 960
    page=pages.dashboard(sample)
    assert "DATA_HERE" not in page and page.count('"name": "Source"') == 0
    assert page.count('"name":"Source"') == 4*n
