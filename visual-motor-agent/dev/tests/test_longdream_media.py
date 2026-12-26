"""Task 00469. A small matched walk, eight wall attempts, and a successful early click."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import longdream_media as media
import mazecursor as maze


START = (0, 2, (1 << 6) | (1 << 7))


def sample():
    lamps = maze.strip.lights(32, 46912)[:, 0]
    history = np.array([[maze.frame(START, 4, lamps[-1])]*24])
    probes = dict(starts=np.array([START]), lights=lamps[None], history=history, shifted=np.array([False]),
                  walk=np.array([[3, 2]*16]), wall=np.array([[3, 2, 3, 1, 2, 3, 2, 1]*4]))

    def predict(key, error):
        free = key == "free"
        ids = [3, 3, 4] if free else probes[key][0]
        frames, policy, after = [], [], []
        c, g, w = START
        for i, a in enumerate(ids):
            policy.append(maze.frame((c, g, w), a, lamps[i]))
            c = maze.move(c, a, w)
            after.append((c, g, w))
            frames.append(maze.frame(after[-1], a, lamps[i]))
        good = np.ones((1, len(ids)), bool)
        if free:
            good[0, -1] = False
        if error:
            good[0, error-1] = False
            frames[error-1][17:24, 9:24] = 37
        return dict(actions=np.array([ids]), results=np.array([frames]), after=np.array([after]),
                    exact=good, hit=np.array([3 if free else 0]), first_error=np.array([error]),
                    policy=np.array([policy]) if free else None)

    return probes, [dict(walk=predict("walk", t), wall=predict("wall", t), free=predict("free", 0))
                    for t in (4, 0)]


def test_contact_and_missed_cursor_are_separate():
    probes, snapshots = sample()
    r, banks = media.trial(probes, snapshots, 0)
    earlier, later = r["wall"]["tracks"]
    assert earlier["kinds"].count("Wall") == 8
    assert earlier["cells"][3:5] == [1, 1]
    assert earlier["cursor"][3] == -1 and earlier["first"] == 4
    assert later["cursor"][3] == 1 and later["first"] == 0
    assert earlier["truth"] == later["truth"]
    assert earlier["wrong"][3] == 2
    assert media.examples(snapshots, probes)["wall"]["Wall fixed"] == (0, 4)
    assert r["free"]["tracks"][0]["hit"] == 3
    assert r["free"]["tracks"][0]["first"] == 0
    np.testing.assert_array_equal(banks["wall"].frames[earlier["result"][3]], snapshots[0]["wall"]["results"][0, 3])


def test_gallery_preserves_cases_and_band_counts(monkeypatch):
    monkeypatch.setattr(maze, "BANDS", ((1, 2), (3, 4), (5, 6)))
    starts = [(0, g, 0) for g in [1, 2, 1, 3, 3, 4, 5, 11, 5]]
    chosen = media.gallery(starts, {"wall": {"Wall missed": (1, 4)}, "free": {"Clean click": (5, 7)}}, 2)
    assert len(chosen) == 6 and {1, 5}.issubset(chosen)
    assert np.bincount(np.array(chosen)//3).tolist() == [2, 2, 2]


def test_reject_wrong_script_timing_and_inconsistent_first_error():
    probes, snapshots = sample()
    probes["shifted"][0] = True
    with pytest.raises(ValueError, match="timing"):
        media.trial(probes, snapshots, 0)
    probes["shifted"][0] = False
    snapshots[1]["free"]["first_error"][0] = 3
    with pytest.raises(ValueError, match="first error"):
        media.trial(probes, snapshots, 0)


def test_gallery_keeps_full_resolution_through_a_terminal_click():
    probes, models = sample()
    r, banks = media.trial(probes, models, 0)
    cases = media.examples(models, probes)
    html = media.dashboard({0: r}, {0: banks}, [], cases)
    assert "__STYLE__" not in html and "__VIEWER__" not in html
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    for key in media.MODES:
        frames = np.asarray(Image.open(BytesIO(base64.b64decode(d["banks"][0][key])))).reshape(-1, 64, 64)
        for i, tr in enumerate(d["rows"][0][key]["tracks"]):
            np.testing.assert_array_equal(frames[tr["result"]], models[i][key]["results"][0])
    assert list(media.story({0: r}, cases))[-1][2] == 2
