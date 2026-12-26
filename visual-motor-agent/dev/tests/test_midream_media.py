"""Task 00485. Restrict the gallery, preserve rejected pixels, and score first arrivals."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image

import mazecursor as maze
import midream_media as media


def sample():
    start = (0, 2, 1 << 6)
    history = np.array([[maze.frame(start)]*24])
    roots = dict(starts=np.array([start]), lamp=maze.strip.lights(1, 48501)[:, 0], live=np.array([3]),
                 actions=np.array([[0, 3, 3, 2], [1, 3, 2, 1], [2, 3, 3, 2], [3, 3, 2, 2]], np.int8),
                 history=history, maze=np.array([7]), step=np.array([6]))
    after = media.trace(np.array([start]*4), roots["actions"])[0]
    real = np.array([[maze.frame(x, a, roots["lamp"][0]) for x, a in zip(steps, commands)]
                     for steps, commands in zip(after, roots["actions"])])
    altered = real.copy()
    altered[0, 1] = maze.frame((2, 2, 1 << 6), 3, roots["lamp"][0])
    altered[1, 1, 16:] = 0
    models = [dict(media.diagnose(media.boards(frames), after), frames=frames) for frames in (real, altered)]
    return roots, after, models


def test_readable_false_claim_and_discarded_correct_wall():
    roots, after, models = sample()
    current = models[1]
    assert current["claim"].tolist() == [2, 0, 3, 2]
    assert current["correct"].tolist() == [False, False, True, True]
    assert current["real"].tolist() == [3, 0, 3, 2]
    assert current["accepted"].tolist() == [True, False, True, True]
    assert current["exact"][1].tolist() == [True, False, True, True]
    cases = media.examples(roots, after, [True, True, True, False], models)
    assert cases["60k · Correct wall stop discarded"] == (1, 2)
    assert cases["60k · False arrival"] == (0, 2)
    assert cases["Clean arrival"] == (2, 3)


def test_all_native_forecasts_and_simulator_paths_are_saved():
    roots, after, models = sample()
    r, b = media.trial(roots, after, models, 0)
    assert r["step"] == 7 and r["maze"] == 8
    assert r["branches"][1]["kinds"][0] == "Wall" and r["branches"][0]["kinds"][0] == "Edge"
    html = media.dashboard({0: r}, {0: b}, {"test": (1, 2)}, {})
    data = json.loads(html.split('id="payload" type="application/json">')[1].split("</script>")[0])
    frames = np.asarray(Image.open(BytesIO(base64.b64decode(data["banks"][0])))).reshape(-1, 64, 64)
    assert data["cases"] == {"test": [0, 1, 2]}
    for i, branch in enumerate(data["rows"][0]["branches"]):
        for q, model in zip(branch["tracks"], models):
            np.testing.assert_array_equal(frames[q["result"]], model["frames"][i])
            np.testing.assert_array_equal(q["cells"][1:], after[i, :, 0])


def test_gallery_keeps_named_branches_from_same_history_once():
    cases = {"stop": (13, 1), "error": (15, 4), "late": (395, 3)}
    selected = media.gallery(100, cases, 12)
    assert len(set(selected)) == len(selected) == 12
    assert {3, 98}.issubset(selected)
    assert media.gallery(1, {"test": (0, 2)}) == [0]
