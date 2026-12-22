"""CPU checks of the route, score and visual comparisons for task 00282."""
import numpy as np
from PIL import Image
import pytest

import reserve_media as M


def summary():
    def row(x):
        return dict(R=x+2, N=x+1, both=x, A=x+3, D=x+4, joint=x+5, order=x+6, Discs=x+7,
                    gaps={str(g): dict(R=x+g+2, N=x+g+1, both=x+g) for g in (16, 12, 8, 6, 4, 3)})

    data = dict(Shared=row(20), Before=row(10))
    for arm, offset in (("Learned", 50), ("Marker", 30)):
        for i, t in enumerate((0, 500, 3000, 6000, 12000, 24000)):
            data[f"{arm}_{t}"] = row(offset+i)
    return data


def clips():
    history = np.arange(36, dtype=np.uint8)[None].repeat(4, axis=0)
    history[2:, :4] += 8
    history[1::2, 4:12] = np.roll(history[::2, 4:12], 4, axis=1)
    future = np.repeat(np.array([[12], [13], [13], [12]], np.uint8), 8, axis=1)
    prediction = np.arange(192, dtype=np.uint8).reshape(6, 4, 8)

    def images(a):
        return np.broadcast_to(a[..., None, None], (*a.shape, 64, 64)).copy()

    return dict(history=images(history), future=images(future), prediction=images(prediction))


def test_axes_and_plot(tmp_path):
    raw = summary()
    data = M.scores(raw)
    assert data.selected[:, 2].tolist() == [10, 20, 31, 33, 35, 55]
    assert data.selected[2].tolist() == [33, 32, 31, 34, 35, 36, 37, 38]
    assert data.gaps[3].tolist() == [36, 37, 39, 41, 45, 49]
    assert data.training[2, 1].tolist() == [54, 53, 52, 64, 68]
    assert data.training[:, 0, 2].tolist() == list(range(30, 36))
    path = tmp_path/"accuracy.png"
    M.accuracy(data, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000
    for invalid in (float("nan"), 101, 95):
        raw["Learned_12000"]["gaps"]["16"]["both"] = invalid
        with pytest.raises(ValueError):
            M.scores(raw)


def test_movie(tmp_path):
    data = M.scores(summary())
    path = tmp_path/"visual.npz"
    np.savez(path, **clips())
    history, future, pred = batch = M.examples(path)
    assert [h for h, _ in M.L.sequence()] == [*range(-35, 9), None]
    assert 22 <= sum(count for _, count in M.L.sequence())/12 <= 35
    for h in (-35, -27, 0, 1, 7, 8, None):
        image = np.asarray(M.frame(batch, data, h))
        for row, y in enumerate((241, 445, 663, 867)):
            if h is not None and h <= 0:
                i = h+35
                xs = range(145, 1953, 202)
                panels = [history[row, k] for k in range(3, i, 4)] + [history[row, i]]
            else:
                i = 6 if h is None else h-1
                xs = (170, 449, 696, 975, 1222, 1469, 1748)
                panels = [future[row, i], *pred[:, row, i]]
            for x, pixels in zip(xs, panels):
                np.testing.assert_array_equal(image[y:y+192:3, x:x+192:3, 1], pixels)


@pytest.mark.parametrize("field", ("history", "future", "prediction"))
def test_mismatched_source(tmp_path, field):
    raw = clips()
    if field == "prediction":
        raw[field] = raw[field][:5]
    else:
        raw[field][1, 4] += 1
    np.savez(tmp_path/"visual.npz", **raw)
    with pytest.raises(ValueError):
        M.examples(tmp_path/"visual.npz")
