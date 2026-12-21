"""Small pixel checks using a synthetic continuation with a partial first page."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import folio_data as D
import folio_media as M


@pytest.fixture
def pair():
    codes = (np.arange(520) % M.BLANK).astype(np.uint8)
    examples = []
    for arm in ("Char", "Page"):
        if arm == "Char":
            pixels = D.render(codes[:40], 16)[8:]
            cells = (np.arange(8, 40) % 16)[:, None]
        else:
            pixels = D.pages(codes[8:])
            cells = np.tile(np.arange(16), (32, 1))
        actual = M.scan(pixels, cells)
        blank = M.scan(np.full_like(pixels, 22), cells)
        optical = M.scan(pixels-10, cells)
        examples.append(M.Example(arm, 1001, 384, pixels[:24], cells, actual, optical,
                                  {0: actual, 3000: optical, 48000: blank}))
    return examples


def test_paired_readout_and_invalid_cells(pair):
    char, page = pair
    np.testing.assert_array_equal(char.actual.ids[:, 0], page.actual.ids[:2].ravel())
    for sample in pair:
        assert M.first_eight(sample.optical, sample.actual) == (8, 8)
        assert M.first_eight(sample.forecasts[48000], sample.actual) == (0, 0)
        assert np.all(sample.forecasts[48000].ids == M.BLANK)
        with pytest.raises(ValueError):
            M.scan(sample.actual.pixels, sample.cells+16)


def test_movie_alignment_and_cell_detail(pair):
    assert len(M.TIMING) == 144
    assert list(dict.fromkeys(M.TIMING)) == list(range(-23, 33))
    for h in (-23, 0, 1, 8, 16, 32):
        im = np.asarray(M.frame(pair, 1, h))
        for a, sample in enumerate(pair):
            left = 24+832*a
            if h <= 0:
                np.testing.assert_array_equal(im[230:614:6, left:left+384:6, 1], sample.history[h+23])
                continue
            r, c = divmod(sample.cells[h-1, 0], 4)
            for j, clip in enumerate((sample.actual, sample.optical, sample.forecasts[48000])):
                x = left+264*j
                expected = clip.pixels[h-1]
                np.testing.assert_array_equal(im[226:482:4, x:x+256:4, 1], expected)
                np.testing.assert_array_equal(im[503:599:6, x:x+96:6, 1], expected[r*16:r*16+16, c*16:c*16+16])


def test_gallery_and_still(pair, tmp_path):
    M.sheet(pair, tmp_path/"figure.png")
    pic = np.asarray(Image.open(tmp_path/"figure.png"))
    assert pic.shape[1] == 960 and (tmp_path/"figure.png").stat().st_size < 200000
    np.testing.assert_array_equal(pic[309:437:2, 505:633:2, 1], pair[1].actual.pixels[0])
    path = tmp_path/"page.html"
    M.gallery([pair]*4, path)
    data = json.loads(path.read_text().split('id="data">')[1].split('</script>')[0])
    assert data["ticks"] == [0, 3000, 48000]
    char, page = data["cases"][1]
    assert char["cells"] == pair[0].cells.ravel().tolist()
    assert page["shots"][0]["ids"] == pair[1].actual.ids.tolist()
    for shot, expected in zip(page["shots"], (pair[1].actual, pair[1].optical, *pair[1].forecasts.values()),
                              strict=True):
        strip = np.asarray(Image.open(BytesIO(b64decode(shot["image"]))))
        for i, frame in enumerate(expected.pixels):
            y, x = np.divmod(i, 8)
            np.testing.assert_array_equal(strip[y*64:y*64+64, x*64:x*64+64], frame)
