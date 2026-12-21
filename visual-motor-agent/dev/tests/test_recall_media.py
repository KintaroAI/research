"""CPU fixtures with a unique panel for each arm, save and horizon."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import recall_media as M


def fixture(tmp_path, arms):
    for arm in arms:
        if arm in M.RECALL:
            saves = [0, 500, 1000, 2000, 6000]
        elif arm in M.REVERSE:
            saves = [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]
        else:
            gap = 1000*int(arm[1:])
            saves = [0]+[gap*(j+1)+j*(gap//40) for j in range(240000//gap)]+[246000]
        (tmp_path/arm).mkdir()
        (tmp_path/arm/"info.json").write_text(json.dumps(dict(saves=saves)))
    return M.schedule(tmp_path)


def sample(plan, motion, i):
    def clip(value):
        x = np.arange(8, dtype=np.uint8)+value
        pixels = np.broadcast_to(x[:, None, None], (8, 64, 64))
        if motion:
            return M.C.Motion(pixels, 1, 2)
        return M.C.Clip(pixels, np.zeros((8, 16), np.int64), np.ones((8, 16), bool))

    keys = [(arm, t) for arm, saves in plan.items() for t in saves]
    shots = {key: clip(8+5*j) for j, key in enumerate(keys)}
    return M.C.Sample("Discs" if motion else "A", (1001, 3001, 3002, 3003)[i],
                      -1 if motion else M.AGES[i], np.full((24, 64, 64), i, np.uint8),
                      clip(5), clip(6), shots)


@pytest.mark.parametrize("arms", [M.RECALL, M.REVERSE, M.VISITS])
def test_same_frames_distinct_clocks(tmp_path, arms):
    plan = fixture(tmp_path, arms)
    spec = M.trial(plan)
    examples = [[sample(plan, m, i) for m in (False, True)] for i in range(4)]
    if arms == M.RECALL:
        assert spec.stages[1].keys == [(arm, 2000) for arm in arms]
    elif arms == M.REVERSE:
        assert spec.stages[0].keys[-1] == ("Reverse", 240000)
    else:
        assert spec.stages[0].keys == list(zip(arms, (240000, 243000, 244500, 245000, 245500)))
        assert spec.stages[1].keys == [(arm, 246000) for arm in arms]
        assert "before visit 12" in M.checkpoint(("G20", 245500))

    timeline = list(M.sequence(spec))
    assert sum(n for _, _, n in timeline) == 24+48*len(spec.stages)
    assert [h for _, h, _ in timeline[:24]] == list(range(-23, 1))
    M.still(spec, examples, tmp_path/"forecast.png")
    im = np.asarray(Image.open(tmp_path/"forecast.png").convert("RGB"))
    assert im.shape[1] == 960 and (tmp_path/"forecast.png").stat().st_size < 200000
    for row, stage in enumerate(spec.stages):
        frame = np.asarray(M.frame(spec, examples[0], stage, None))
        for j, s in enumerate(examples[0]):
            y, v = 183+426*row+172*j, 265+330*j
            for col, key in enumerate(stage.keys, 6-len(stage.keys)):
                x, u = 116+140*col, 180+268*col
                expected = s.forecasts[key].pixels[6+j]
                np.testing.assert_array_equal(im[y:y+128:2, x:x+128:2, 1], expected)
                np.testing.assert_array_equal(frame[v:v+256:4, u:u+256:4, 1], expected)

    M.gallery(spec, examples, tmp_path/"comparison.html")
    html = (tmp_path/"comparison.html").read_text()
    data = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert data["keys"] == [[arm, t] for arm, ticks in plan.items() for t in ticks]
    for j, key in enumerate(data["keys"]):
        src = data["examples"][2][1]["shots"][j+2]["image"]
        pixels = np.asarray(Image.open(BytesIO(b64decode(src))))
        np.testing.assert_array_equal(pixels[:, 448:], examples[2][1].forecasts[tuple(key)].pixels[-1])


def test_reject_wrong_schedule(tmp_path):
    fixture(tmp_path, M.VISITS)
    (tmp_path/"G20"/"info.json").write_text(json.dumps(dict(saves=[0, 240000, 246000])))
    with pytest.raises(ValueError, match="G20"):
        M.schedule(tmp_path)
