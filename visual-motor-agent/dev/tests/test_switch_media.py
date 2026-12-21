"""Matched-history media with a deliberately irregular training schedule."""
import json

import numpy as np
from PIL import Image
import pytest

import shift_data as D
import shift_media as M
import switch_media as S


def schedule():
    return dict(saves=[0, 500, 1500, 2000], directions="RLLR", tests=["right", "left"])


def test_saved_direction_is_the_episode_just_finished():
    info = schedule()
    assert S.labels(info) == {0: "0 · Initial", 500: "500 · Right", 1500: "1,500 · Left", 2000: "2,000 · Right"}
    info.update(saves=[0, 23500, 24000, 95500, 96000], directions="RL"*96)
    titles = S.labels(info)
    assert S.columns(titles)[-2:] == ("95,500 · Right", "96,000 · Left")
    assert titles[23500] == "23,500 · Right"
    info.update(directions="RL"*95+"RR")
    assert S.columns(S.labels(info))[-2:] == ("95,500 · Right", "96,000 · Right")
    for changes in (dict(directions="RL"), dict(saves=[0, 123, 96000]), dict(tests=["right"])):
        with pytest.raises(ValueError):
            S.labels(dict(info, **changes))


@pytest.fixture
def examples():
    result = {}
    for test in S.TESTS:
        ref = D.exam(test)
        result[test] = []
        for p in range(7):
            x, y = ref["history"][p, 0], ref["future"][p, 0]
            actual = M.scan(D.render(y))
            old = M.clip(D.render(np.tile(x[-1], (8, 1))), None)
            correct = M.clip(D.render(y), None)
            partial = y.copy()
            partial[:, :3 if test == "right" else 5] = x[-1, :3 if test == "right" else 5]
            forecasts = {0: old, 500: correct, 1500: old, 2000: M.clip(D.render(partial), None)}
            s = M.Scene(test, "Pixels", p, 1001, D.render(x), M.GLYPHS[x], actual, correct, forecasts)
            result[test].append([s]*4)
    return result


def test_paired_score_and_panels(examples):
    pair = [examples[test][3][0] for test in S.TESTS]
    assert S.paired(pair, 7, 1500) == 0
    assert S.paired(pair, 7, 2000) == 11
    titles = S.labels(schedule())
    im = np.asarray(S.frame(pair, "Test schedule", titles, 7))
    for a, s in enumerate(pair):
        for j, tick in enumerate((1500, 2000)):
            y, x = 251+307*a, 1086+286*j
            np.testing.assert_array_equal(im[y:y+256:4, x:x+256:4, 1], s.forecasts[tick].pixels[6])


def test_gallery_and_still(examples, tmp_path):
    titles = S.labels(schedule())
    path = tmp_path/"comparison.html"
    S.gallery(examples, "Test schedule", titles, path)
    html = path.read_text()
    data = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert data["ticks"] == list(titles)
    assert data["labels"] == list(titles.values())
    assert set(data["tests"]) == set(S.TESTS)
    assert "correct under both histories" in html
    assert "Before left" not in html and "48k" not in html and "back right" not in html
    for test in S.TESTS:
        clips = data["tests"][test][0][0]["clips"]
        assert len(clips) == len(titles)+2
        assert clips[-1]["ids"] == examples[test][0][0].forecasts[2000].ids.tolist()
    S.still(examples, "Test schedule", titles, tmp_path/"still.png")
    still = np.asarray(Image.open(tmp_path/"still.png"))
    np.testing.assert_array_equal(still[182:310:2, 796:924:2, 1], examples["right"][0][2].forecasts[2000].pixels[6])
