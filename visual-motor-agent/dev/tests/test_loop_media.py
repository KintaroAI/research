"""CPU fixtures for the memory and interference media in task 00281."""
import numpy as np
from PIL import Image
import pytest

import loop_media as M


def trial():
    def metrics(x):
        return dict(R=x+10, N=x+5, both=x, joint=x+6, order=x+2, Discs=x+4,
                    gaps={str(g): dict(R=x+g+4, N=x+g+3, both=x+g) for g in reversed(M.GAPS)})

    table = {arm: metrics(5*j) for j, arm in enumerate(M.BASE)}
    for j, name in enumerate(M.ARMS):
        for i, t in enumerate(M.TIMES):
            for suffix, offset in (("", 0), ("_restored", 40)):
                table[f"{name}_{t}{suffix}"] = metrics(10*j+i+offset)
    return dict(reversed(table.items()))


def clips():
    h = np.zeros((4, 36), np.uint8)
    h[:, :4] = np.array([4, 4, 5, 5])[:, None]
    h[::2, 4:12] = np.arange(8)
    h[1::2, 4:12] = np.roll(h[::2, 4:12], 4, axis=1)
    h[:, 12:] = np.arange(24)+12
    f = np.repeat(np.array([[12], [13], [13], [12]], np.uint8), 8, axis=1)
    pred = np.arange(256, dtype=np.uint8).reshape(8, 4, 8)

    def panels(x):
        return np.broadcast_to(x[..., None, None], (*x.shape, 64, 64)).copy()

    return dict(history=panels(h), future=panels(f), prediction=panels(pred))


def test_gap_and_learning_axes(tmp_path):
    summary = trial()
    data = M.scores(summary)
    assert data.initial[:, 0].tolist() == [10, 15, 20, 25, 30]
    assert data.before[2].tolist() == [17, 18, 20, 22, 26, 30]
    assert data.after[2, :, 2].tolist() == [28, 29, 31, 33, 37, 41]
    assert data.live[1, :, 2].tolist() == list(range(10, 16))
    assert data.restored[1, :, 0].tolist() == list(range(60, 66))
    path = tmp_path/"accuracy.png"
    M.accuracy(data, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    summary["Budget_3000_restored"]["R"] = np.nan
    with pytest.raises(ValueError):
        M.scores(summary)
    summary["Budget_3000_restored"]["R"] = 0
    with pytest.raises(ValueError):
        M.scores(summary)


def test_video_order_and_timing(tmp_path):
    path = tmp_path/"visual.npz"
    np.savez(path, **clips())
    history, future, prediction = inputs = M.examples(path)
    data = M.scores(trial())
    assert [h for h, _ in M.sequence()] == [*range(-35, 9), None]
    assert 22 <= sum(count for _, count in M.sequence())/12 <= 35
    for h in (-35, -29, -25, -14, 0, 1, 7, 8, None):
        image = np.asarray(M.frame(inputs, data, h))
        for row in range(4):
            y = 241+204*row+14*(row//2)
            if h is not None and h <= 0:
                now = h+35
                panels = [history[row, j] for j in range(3, now, 4)] + [history[row, now]]
            else:
                q = 6 if h is None else h-1
                panels = [future[row, q], *prediction[:, row, q]]
            for col, pixels in enumerate(panels):
                x = 145+202*col
                np.testing.assert_array_equal(image[y:y+192:3, x:x+192:3, 1], pixels)


@pytest.mark.parametrize("field,index", [("history", (0, 0)), ("history", (3, 9)),
                                         ("history", (1, 23)), ("future", (2, 4)), ("prediction", None)])
def test_corrupt_examples(tmp_path, field, index):
    raw = clips()
    if index is None:
        raw[field] = raw[field][:-1]
    else:
        raw[field][index] += 1
    np.savez(tmp_path/"visual.npz", **raw)
    with pytest.raises(ValueError):
        M.examples(tmp_path/"visual.npz")
