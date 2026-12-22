"""CPU fixtures for task 00284. Keep all four initializations and both controls separate."""
import numpy as np
from PIL import Image
import pytest

import start_media as M


def summary():
    def row(x):
        return dict(R=x+2, N=x+1, both=x, A=x+3, D=x+4, joint=x+5, order=x+6, Discs=x+7,
                    gaps={str(g): dict(R=x+g+2, N=x+g+1, both=x+g) for g in (16, 12, 8, 6, 4, 3)})

    data = dict(RetrievedZero_24000=row(60), LearnedZero_24000=row(70))
    for arm, offset in (("Retrieved", 40), ("Zero", 20), ("Learned", 30), ("Familiar", 10)):
        for i, t in enumerate((0, 500, 3000, 6000, 12000, 24000)):
            data[f"{arm}_{t}"] = row(offset+i if t else 0)
    return data


def test_order_and_controls(tmp_path):
    data = M.scores(summary())
    assert data.selected[:, 2].tolist() == [0, 15, 25, 35, 45, 70, 60]
    assert data.selected[2].tolist() == [27, 26, 25, 28, 29, 30, 31, 32]
    assert data.gaps[3].tolist() == [48, 49, 51, 53, 57, 61]
    assert data.gaps[-1].tolist() == [63, 64, 66, 68, 72, 76]
    assert data.training[2].tolist() == [0, 31, 32, 33, 34, 35]
    assert data.training[:, 4].tolist() == [14, 24, 34, 44]
    path = tmp_path/"accuracy.png"
    M.accuracy(data, path)
    assert Image.open(path).width == 960 and path.stat().st_size < 200000


@pytest.mark.parametrize("arm", ["Learned_0", "Zero_0", "LearnedZero_24000", "RetrievedZero_24000"])
def test_mismatch_or_invalid(arm):
    raw = summary()
    if arm.endswith("_0"):
        raw[arm]["A"] += 1
    else:
        raw[arm]["gaps"]["12"]["both"] = 95
    with pytest.raises(ValueError):
        M.scores(raw)


def test_pixels_and_timing(tmp_path):
    def panels(x):
        return np.broadcast_to(x[..., None, None], (*x.shape, 64, 64)).astype(np.uint8)

    h = np.arange(36)[None].repeat(4, axis=0)
    h[2:, :4] += 8
    h[1::2, 4:12] = np.roll(h[::2, 4:12], 4, axis=1)
    path = tmp_path/"visual.npz"
    np.savez(path, history=panels(h), future=panels(np.repeat([[12], [13], [13], [12]], 8, axis=1)),
             prediction=panels(np.arange(192).reshape(6, 4, 8)))
    history, future, pred = clips = M.examples(path)
    scores = M.scores(summary())
    assert M.MOVIE == ("Zero_0", "Familiar_24000", "Zero_24000", "Learned_24000", "Retrieved_24000", "LearnedZero_24000")
    assert [h for h, _ in M.L.sequence()] == [*range(-35, 9), None]
    assert 22 <= sum(count for _, count in M.L.sequence())/12 <= 35
    for h in (-35, -32, -31, -23, 0, 1, 7, 8, None):
        image = np.asarray(M.frame(clips, scores, h))
        for row, y in enumerate((241, 445, 663, 867)):
            if h is not None and h <= 0:
                i = h+35
                expected = [history[row, k] for k in range(3, i, 4)] + [history[row, i]]
                xs = [145+202*j for j in range(len(expected))]
            else:
                i = 6 if h is None else h-1
                xs = (170, 449, 696, 975, 1222, 1469, 1748)
                expected = [future[row, i], *pred[:, row, i]]
            for x, pixels in zip(xs, expected, strict=True):
                np.testing.assert_array_equal(image[y:y+192:3, x:x+192:3, 1], pixels)
