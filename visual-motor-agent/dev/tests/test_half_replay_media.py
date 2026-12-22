"""CPU regression tests of clock alignment, selection and decoded tile order."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import half_replay_media as M


def fixture():
    curve = {}
    for j, t in enumerate(M.TICKS):
        curve[str(t)] = dict(QuarterLong=dict(A=88, Discs=56-j),
                             HalfReplay=dict(A=88, Discs=56-min(j, 5)),
                             Quarter=dict(A=88, Discs=56-min(1, j)))
    counts = dict(total=20, fork=15, hits=dict(QuarterLong=10, HalfReplay=12, Quarter=13),
                  from_fork=dict(QuarterLong=9, HalfReplay=11, Quarter=10))
    discs = dict(**counts, recordings={str(n): counts for n in M.cross_discs.OPEN})
    summary = dict(curve=curve, paired=dict(A=counts, Discs=discs))

    def clips(pixels):
        return np.broadcast_to(pixels[..., None, None], (*pixels.shape, 64, 64))

    j, a, p, h = np.indices((26, 3, 8, 8), dtype=np.uint8)
    values = j*4+40*(j > 1)*a+8*p+h
    return M.Data(summary, M.percentages(summary), clips(np.arange(192, dtype=np.uint8).reshape(8, 24)),
                  clips(np.arange(64, dtype=np.uint8).reshape(8, 8)), clips(values.astype(np.uint8)),
                  np.zeros(values.shape, int), [])


def test_replay_clock_and_shared_prefix():
    assert [M.exposure(j) for j in (0, 1, 2, 25)] == [0, 0, 500, 12000]
    data = fixture()
    assert data.scores[-1, :, 1].tolist() == [31, 51, 55]
    assert [j for j, h, _ in M.sequence() if h is None] == list(range(26))
    data.summary["curve"]["40000"]["HalfReplay"]["A"] += 1
    with pytest.raises(ValueError):
        M.percentages(data.summary)


def test_selection_excludes_fixed_and_overlapping_rows():
    # Fork errors exclude row 1. Rows 2, 3, 4 represent distinct outcomes.
    fork = [[1, 1], [0, 1], [1, 1], [1, 1], [1, 1]]
    none = [[0, 0], [0, 0], [0, 1], [1, 1], [1, 0]]
    half = [[1, 1], [1, 1], [1, 1], [1, 1], [1, 0]]
    full = [[0, 0], [0, 0], [1, 1], [0, 1], [1, 1]]
    hits = np.array((fork, none, half, full), dtype=bool)
    assert M.selected_rows(hits) == [("Half > Full", 3), ("Full > Half", 4), ("Both > None", 2)]
    assert M.selected_rows(hits[:, :2]) == []


def test_figure_and_movie(tmp_path):
    data = fixture()
    M.accuracy(data, tmp_path/"accuracy.png")
    M.still(data, tmp_path/"forecast.png")
    for name in ("accuracy", "forecast"):
        assert Image.open(tmp_path/f"{name}.png").width == 960
        assert (tmp_path/f"{name}.png").stat().st_size < 200000
    still = np.asarray(Image.open(tmp_path/"forecast.png"))
    for i, (p, h) in enumerate(((7, 7), (3, 6), (0, 6))):
        y = 141+177*i
        refs = [data.history[p, -1], data.future[p, h], data.clips[0, 0, p, h], *data.clips[-1, :, p, h]]
        for k, ref in enumerate(refs):
            x = 154+133*k
            np.testing.assert_array_equal(still[y:y+128:2, x:x+128:2], ref)
    for j, h in ((0, 1), (5, None), (25, 8)):
        image = np.asarray(M.frame(data, j, h))
        for i, p in enumerate((7, 3)):
            y = 250+380*i
            for a in (0, 1, 2):
                x = 409+266*a
                expected = data.clips[j, a, p, h-1 if h else 7-i]
                np.testing.assert_array_equal(image[y:y+256:4, x:x+256:4, 1], expected)


def test_all_gallery_checkpoints(tmp_path):
    data = fixture()
    M.gallery(data, tmp_path/"comparison.html")
    html = (tmp_path/"comparison.html").read_text()
    d = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert d["names"] == ["None", "Half", "Full"]
    assert len(d["clips"]) == 26
    for j, a, p in np.ndindex(26, 3, 8):
        img = np.asarray(Image.open(BytesIO(b64decode(d["clips"][j][a][p]))))
        np.testing.assert_array_equal(img.reshape(64, 8, 64).transpose(1, 0, 2), data.clips[j, a, p])
