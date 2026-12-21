"""CPU tests for the phase clock and exact matched panels."""
import json
from base64 import b64decode
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

import held_media as M


@pytest.fixture
def sample():
    images = M.D.pages(np.arange(128, dtype=np.uint8) % 65)
    actual = M.scan(images)
    optical = M.scan(images-10)
    blank = M.scan(np.full_like(images, 22))
    return M.Sample(1001, np.tile(images, (3, 1, 1)), actual, optical, {k: blank for k in M.D.SAVES})


def test_clock_and_reading(sample):
    for p in range(7):
        timing = M.timing(p)
        assert len(timing) == 84 and sorted(set(timing)) == list(range(-23, 9))
        assert [h for h in range(1, 9) if M.stage(p, h) == "New page"] == list(range(7-p, min(9, 14-p)))
    assert M.score(sample, sample.optical, 6) == (16, 16)
    assert M.score(sample, sample.forecasts[48000], 0) == (0, 0)
    with pytest.raises(ValueError):
        M.scan(sample.history)


def test_common_page_and_clock_pixels(sample):
    for h in (0, 1, 7, 8):
        im = np.asarray(M.frame([sample]*8, 6, h))
        for a in range(2):
            x = 24+832*a
            if h == 0:
                np.testing.assert_array_equal(im[220:604:6, x:x+384:6, 1], sample.history[-1])
            else:
                for j, clip in enumerate(sample.panels()):
                    left = x+264*j
                    np.testing.assert_array_equal(im[262:518:4, left:left+256:4, 1], clip.pixels[h-1 if a else 0])


def test_still_and_gallery(sample, tmp_path):
    M.still([sample]*8, tmp_path/"still.png")
    pic = np.asarray(Image.open(tmp_path/"still.png"))
    np.testing.assert_array_equal(pic[391:519:2, 416:544:2, 1], sample.optical.pixels[6])
    M.gallery([[sample]*8]*4, tmp_path/"local.html")
    data = json.loads((tmp_path/"local.html").read_text().split('id="data">')[1].split('</script>')[0])
    assert data['ticks'] == list(M.D.SAVES)
    film = data["examples"][1][7]["clips"][1]
    strip = np.asarray(Image.open(BytesIO(b64decode(film["image"]))))
    np.testing.assert_array_equal(strip[:, 384:448], sample.optical.pixels[6])
