"""CPU tests of the paired inputs, forecast panels and plots for task 00280."""
import numpy as np
from PIL import Image
import pytest

import priming_media as M


def trial():
    def metrics(v):
        return dict(A=v, D=v+1, joint=v+2, age0=v+3, age0_8=v+4, other=v+5, order=v+6, Discs=v+7)

    return dict(calibration={name: metrics(10*j) for j, name in reversed(list(enumerate(M.METHODS)))},
                retention={name: {str(t): metrics(j*20+i) for i, t in enumerate(M.TIMES)}
                           for j, name in enumerate(M.POLICIES)})


def clips():
    h = np.arange(5*24, dtype=np.uint8).reshape(5, 24)
    h[1, -1] = h[0, -1]
    h[2] = np.repeat([90, 91, 92, 93], [4, 4, 8, 8])
    h[3] = np.r_[h[2, 4:8], h[2, :4], h[2, 8:]]
    f = np.full((5, 8), 208, np.uint8)
    f[:2, :6] = h[:2, -1:]
    f[0, 6:] = 41
    f[1, 6:] = 42
    f[2:4] = h[2:4, :1]
    pred = np.arange(7*5*8).reshape(7, 5, 8).astype(np.uint8)

    def panels(x):
        return np.broadcast_to(x[..., None, None], (*x.shape, 64, 64)).copy()

    return dict(history=panels(h), future=panels(f), prediction=panels(pred))


def test_chart_metric_order_and_scale(tmp_path):
    summary = trial()
    calibration, retention = M.scores(summary)
    assert calibration[:, 3].tolist() == [3, 13, 23, 33, 43, 53, 63]
    assert retention[3, :, 6].tolist() == list(range(66, 72))
    for values in ([0, 0], [100, 100], [0, 100], [78.9, 89.1]):
        grid = M.limits(np.array(values))
        assert 0 <= grid[0] <= min(values) <= max(values) <= grid[-1] <= 100
        assert 2 <= len(grid) <= 5
    path = tmp_path/"accuracy.png"
    M.accuracy(calibration, retention, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    summary["retention"]["Gated"]["500"]["order"] = float("nan")
    with pytest.raises(ValueError):
        M.scores(summary)


def test_video_panels(tmp_path):
    file = tmp_path/"visual.npz"
    np.savez(file, **clips())
    data = M.examples(file)
    calibration = M.scores(trial())[0]
    assert [h for h, _ in M.sequence()] == [*range(-23, 9), None]
    history, future, prediction = data
    for h in (-23, 0, 1, 7, 8, None):
        image = np.asarray(M.frame(data, calibration, h))
        for row in range(4 if h is None else 5):
            y = 196+206*row+13*(row//2)
            if h is not None and h <= 0:
                expected = [history[row, k] if k <= h+23 else None for k in (23+h, 0, 4, 8, 12, 16, 20, 23)]
            else:
                i, t = (row % 2, 6 + row//2) if h is None else (row, h-1)
                expected = [future[i, t], *prediction[:, i, t]]
            for col, pixels in enumerate(expected):
                if pixels is not None:
                    x = 163+202*col
                    np.testing.assert_array_equal(image[y:y+192:3, x:x+192:3, 1], pixels)


@pytest.mark.parametrize("field,index", [("history", (3, 9)), ("history", (1, 23)),
                                         ("future", (0, 7)), ("future", (3, 1)), ("prediction", None)])
def test_corrupt_examples(tmp_path, field, index):
    raw = clips()
    if index is None:
        raw[field] = raw[field][:-1]
    else:
        raw[field][index] += 1
    np.savez(tmp_path/"visual.npz", **raw)
    with pytest.raises(ValueError):
        M.examples(tmp_path/"visual.npz")
