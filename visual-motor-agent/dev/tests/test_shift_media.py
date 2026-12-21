"""All tests use CPU frames, synthetic model outputs and registered exam pages."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import shift_data as D
import shift_media as M


def fixture(test, phase, returning):
    data = D.exam(test)
    past, future = data["history"][phase, 66], data["future"][phase, 66]
    actual = M.scan(D.render(future))
    recovered = M.clip(actual.pixels-5, future if returning else None)
    ticks = D.RETURN if returning else D.SAVES
    forecasts = {t: M.clip(D.render(np.roll(future, k+1, axis=1)), future if returning else None)
                 for k, t in enumerate(ticks)}
    return M.Scene(test, "Symbols" if returning else "Pixels", phase, 3002, D.render(past), M.GLYPHS[past],
                   actual, recovered, forecasts)


@pytest.mark.parametrize("returning", [False, True])
def test_clock_rollover_and_distinct_readers(returning):
    for test in ("right", "left"):
        for phase in range(7):
            s = fixture(test, phase, returning)
            assert np.flatnonzero(s.order[-1] == M.TRACK).item() == 15
            assert np.flatnonzero(s.actual.ids[6] == M.TRACK).item() == (0 if test == "right" else 14)
            np.testing.assert_array_equal(s.actual.ids[6-phase], s.actual.ids[6])
            if phase < 6:
                np.testing.assert_array_equal(s.actual.ids[5-phase], s.order[-1])
            assert not (s.forecasts[0].ids == s.actual.ids).any()
            if returning:
                np.testing.assert_array_equal(s.forecasts[0].direct, s.actual.ids)
            else:
                assert s.forecasts[0].direct is None
    with pytest.raises(ValueError):
        M.clip(s.actual.pixels, np.full((8, 16), 16))


@pytest.mark.parametrize("returning", [False, True])
def test_panels_and_gallery(returning, tmp_path):
    scenes = {test: [[fixture(test, p, returning)]*4 for p in range(7)]
              for test in (("right", "left") if returning else ("right",))}
    s = scenes["right"][3][0]
    pic = np.asarray(M.frame(s, 7))
    size, stride, first = (256, 272, 24) if returning else (320, 400, 72)
    clips = [s.history[-1], s.actual.pixels[6], s.optical.pixels[6]]
    clips.extend(s.forecasts[t].pixels[6] for t in ((0, 48000, 54000) if returning else (48000,)))
    for j, expected in enumerate(clips):
        x = first+j*stride
        np.testing.assert_array_equal(pic[287:287+size:size//64, x:x+size:size//64, 1], expected)
    M.still(scenes, tmp_path/"still.png")
    assert Image.open(tmp_path/"still.png").size == (960, 1120)
    M.gallery(scenes, tmp_path/"compare.html")
    html = (tmp_path/"compare.html").read_text()
    data = json.loads(html.split('id="data">')[1].split('</script>')[0])
    src = data["tests"]["right"][3][0]["clips"][-1]
    png = np.asarray(Image.open(BytesIO(b64decode(src["image"]))))
    np.testing.assert_array_equal(png[:, 384:448], clips[-1])
    assert data["ticks"] == list(D.RETURN if returning else D.SAVES)
