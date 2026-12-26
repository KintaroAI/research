"""Task 00473. Moving centers, matched movies and wrapped native views."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import wandiscs_media as media


def fixture(n=1):
    data = dict(group=np.arange(n) % 4, episodes=np.arange(n), origin=np.arange(n)+240,
                positions=np.full((n, 32, 4, 2), 32.5), eligible=np.ones((n, 8, 4), bool))
    for key in media.SOURCES:
        data[key] = dict(found=data["eligible"].copy(), shifts=np.zeros((n, 8, 4, 2), np.int8),
                         edge=np.zeros((n, 32)), motion=np.zeros((n, 31)), contrast=np.full((n, 32), 100))
    return data


def test_gallery_covers_all_recordings_video_and_diagnostics():
    data = fixture(80)
    data["64"]["shifts"][4, 2, 0] = (-2, 1)
    data["256"]["found"][8, 3, 2] = False
    data["positions"][12, 30, 3] = (62.2, 63.9)
    examples = media.examples(data)
    assert examples["256 restores center"] == (4, 26, 0)
    assert examples["256 read error"] == (8, 27, 2)
    assert examples["Wraparound"] == (12, 30, 3)
    ids = media.gallery(data, examples)
    np.testing.assert_array_equal(np.bincount(data["group"][ids]), [4, 4, 4, 4])
    assert {0, 1, 2, 3, 4, 8, 12} <= set(ids)
    movie = list(media.story(data))
    assert len(movie) == 128
    assert {i for i, _, _, _ in movie} == {0, 1, 2, 3}
    for slot in range(4):
        assert [t for _, t, s, _ in movie if s == slot] == list(range(32))


def test_displacement_and_motion_units():
    tr = fixture()["64"]
    tr["found"][0, 0, 3] = False
    tr["shifts"][0, 0, 1:3] = [(0, -2), (1, 2)]
    assert [media.status(tr, 0, 0, j) for j in range(4)] == ["Centered", "Within 2 px", "Outside 2 px", "Miss"]
    total = np.arange(31)[None]**2*4096
    scores = dict(pairs=np.ones((1, 32)), contrast=np.full((1, 32), 80),
                  test_edge_sse=np.full((1, 32), 32), test_aligned=np.full((1, 32), 60),
                  test_motion_sse=total, test_shifts=tr["shifts"], test_found=tr["found"])
    row = media.metrics(scores, "test")
    assert row["edge"][0, 0] == 4
    assert row["contrast"][0, 0] == 75
    assert row["motion"][0, 23] == 23


def test_zoom_wraps_both_edges_at_each_scale():
    for factor in (1, 2, 3, 4):
        size = factor*64
        tile = (np.arange(size*size).reshape(size, size) % 251).astype(np.uint8)
        expected = np.roll(tile, (12*factor, -51*factor), (0, 1))[:24*factor, :24*factor]
        np.testing.assert_array_equal(media.crop(tile, (63.9, 0.1)), expected)


def test_dashboard_keeps_32_frames_and_native_bytes():
    def image(blob):
        return np.asarray(Image.open(BytesIO(base64.b64decode(blob))))

    rng = np.random.default_rng(473)
    pooled = {k: rng.integers(0, 255, (1, 32, 64, 64), dtype=np.uint8) for k in media.KEYS}
    native = {"original": pooled["original"]}
    for k in media.SIZES:
        scale = int(k)//64
        native[k] = pooled[k].repeat(scale, -1).repeat(scale, -2)
    native["192"][0, 5, 35, 35] += 1
    data = fixture()
    html = media.dashboard(native, pooled, data, {})
    payload = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    row = payload["rows"][0]
    readout = image(row["pooled"]).reshape(5, 32, 64, 64)
    for j, k in enumerate(media.KEYS):
        np.testing.assert_array_equal(readout[j], pooled[k][0])
        if j >= 2:
            np.testing.assert_array_equal(image(row["native"+k]).reshape(native[k].shape), native[k])
    pooled["192"][0, 5, 11, 11] += 1
    with pytest.raises(AssertionError):
        media.record(native, pooled, data, 0)
