"""CPU checks on the open letter grids and synthetic forecasts."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import cross_data as D
import cross_media as M


def letter(test, age):
    data = D.exam(test)
    past, future = data["history"][age, 33], data["future"][age, 33]
    actual = M.scan(D.render(future))
    wrong = M.scan(D.render(np.roll(future, 1, axis=1)))
    optical = M.scan(actual.pixels-1)
    return M.Sample(test, 3001, age, D.render(past), actual, optical,
                    {0: wrong, 960000: actual, 1200000: wrong, 1206000: optical})


def motion():
    pixels = np.broadcast_to(np.arange(24, dtype=np.uint8)[:, None, None], (24, 64, 64))
    actual = M.Motion(pixels[:8], 2, 2)
    optical = M.Motion(pixels[8:16], 1, 2)
    wrong = M.Motion(pixels[16:], 0, 2)
    return M.Sample("Discs", 3001, -1, pixels, actual, optical,
                    {0: wrong, 960000: actual, 1200000: wrong, 1206000: optical})


def test_same_final_input_different_targets():
    a, d = pair = [letter(test, 0) for test in ("A", "D")]
    np.testing.assert_array_equal(a.history[-1], d.history[-1])
    assert M.paired(pair, 6, 960000) == (0, 0)
    assert M.paired(pair, 7, 960000) == (14, 14)
    assert M.paired(pair, 7, 1200000) == (0, 14)
    assert M.paired(pair, 7, 1206000) == (14, 14)
    assert M.note(d, d.optical, 7) == "16/16 · 16 clear"
    for age in range(7):
        schedule = M.timing(age)
        assert schedule[:24] == list(range(-23, 1))
        assert len(schedule) == 84 and sorted(schedule) == schedule
        assert schedule.count(7-age) == (10 if age else 22)


@pytest.mark.parametrize("other", ["D", "Discs"])
def test_matches_pixels_and_horizons(tmp_path, other):
    samples = {"A": [[letter("A", p)]*4 for p in range(7)]}
    samples[other] = [[motion()]*4] if other == "Discs" else [[letter("D", p)]*4 for p in range(7)]
    first = M.pair_at(samples, 0, 2)
    last = M.pair_at(samples, 6, 1)
    if other == "Discs":
        assert first[1] is last[1]
        assert M.note(first[1], first[1].optical, 7) == "Scored at +8"
        assert M.note(first[1], first[1].optical, 8) == "1/2 food"
    else:
        assert first[1].age == 0 and last[1].age == 6

    M.still(samples, tmp_path/"still.png")
    im = np.asarray(Image.open(tmp_path/"still.png"))
    assert im.shape == (1152, 960, 3)
    for row, pair in enumerate((first, last)):
        observed = np.asarray(M.frame(pair, -23))
        for j, s in enumerate(pair):
            x = 32+896*j
            np.testing.assert_array_equal(observed[245:629:6, x:x+384:6, 1], s.history[0])
            h = 8 if s.test == "Discs" else 7
            movie = np.asarray(M.frame(pair, h))
            still_y, movie_y = 187+471*row+172*j, 262+330*j
            refs = [s.history[-1], s.actual.pixels[h-1], s.optical.pixels[h-1]]
            refs.extend(s.forecasts[t].pixels[h-1] for t in (960000, 1200000, 1206000))
            for k, ref in enumerate(refs):
                x, u = 116+140*k, 180+268*k
                np.testing.assert_array_equal(im[still_y:still_y+128:2, x:x+128:2, 1], ref)
                np.testing.assert_array_equal(movie[movie_y:movie_y+256:4, u:u+256:4, 1], ref)

    M.gallery(samples, tmp_path)
    html = (tmp_path/"comparison.html").read_text()
    data = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert data["ticks"] == [0, 960000, 1200000, 1206000]
    assert len(data["tests"][other]) == (1 if other == "Discs" else 7)
    shot = data["tests"][other][-1][1]["shots"][-1]
    image = np.asarray(Image.open(BytesIO(b64decode(shot["image"]))))
    np.testing.assert_array_equal(image[:, 448:], last[1].forecasts[1206000].pixels[-1])
