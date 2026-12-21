"""Task 00237. Match pixels, locator bars and scores in all three outputs."""
from base64 import b64decode
import io
import json
import re

import numpy as np
from PIL import Image, ImageColor
import pytest

import duration_media as M


@pytest.fixture
def sample(monkeypatch):
    frames = np.full((192, 64, 64), 20, np.uint8)
    frames[np.arange(192), 30, 32] = 255
    frames[:, 3, 4] = np.arange(192)
    calls = []

    def fake(offset, source, phase):
        calls.append((offset, phase))
        assert source is frames
        return source-offset

    monkeypatch.setattr(M, "reconstruct", fake)
    scene = M.compare("Breakout", frames, [1, 2, 3])
    assert calls == [(1, 0), (2, 0), (3, 0)]
    return scene


def test_actual_checkpoint_order_and_full_frame_scores(sample):
    assert M.TICKS == (40000, 60000, 80000)
    assert sample.errors[15] == ["1.00", "2.00", "3.00"]
    assert sample.crops[15] == (24, 22)


def test_video_columns_show_one_crop_from_the_original(sample):
    image = np.frombuffer(next(M.movie(sample)), dtype=np.uint8).reshape(960, 1536, 3)
    for j, clip in enumerate(sample.clips):
        left = 44 + j*376
        np.testing.assert_array_equal(image[178:498:5, left:left+320:5, 1], clip[0])
        np.testing.assert_array_equal(image[542:862:20, left:left+320:20, 1], clip[0, 22:38, 24:40])
        assert tuple(image[168, left+24*5]) == ImageColor.getrgb(M.GOLD)


def test_report_still_and_lossless_offline_frames(sample, tmp_path):
    path, html = tmp_path / "duration.png", tmp_path / "comparison.html"
    M.sheet([sample], path)
    assert path.stat().st_size < 200000
    still = np.asarray(Image.open(path))
    assert still.shape[1] <= 960
    M.gallery([sample], path, html)
    text = html.read_text()
    assert 'src="http' not in text
    assert b64decode(re.search('base64,([^"]+)', text).group(1)) == path.read_bytes()
    gallery = json.loads(re.search('<script type="application/json" id="data">(.*?)</script>', text).group(1))
    assert gallery["columns"] == ["Original", "40k updates", "60k updates", "80k updates"]
    row = gallery["scenes"][0]
    assert row["crops"][15] == [24, 22] and row["errors"] == sample.errors
    for j, clip in enumerate(sample.clips):
        left = 36 + 232*j
        np.testing.assert_array_equal(still[154:346:3, left:left+192:3, 0], clip[15])
        np.testing.assert_array_equal(still[360:552:12, left:left+192:12, 0], clip[15, 22:38, 24:40])
        strip = np.asarray(Image.open(io.BytesIO(b64decode(row["images"][j]))))
        for t in range(192):
            x, y = (t % 12)*64, (t//12)*64
            np.testing.assert_array_equal(strip[y:y+64, x:x+64], clip[t])


def test_short_stream_is_rejected():
    with pytest.raises(ValueError):
        M.compare("Discs", np.zeros((191, 64, 64), np.uint8), [1, 2, 3])
