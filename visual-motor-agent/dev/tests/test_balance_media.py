"""CPU checks of the comparison clocks, forecasts and three-world reader."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import balance_media as M


def make_plan(tmp_path, arms):
    def info(arm, ticks, three=False):
        path = tmp_path/arm
        path.mkdir()
        (path/"info.json").write_text(json.dumps({"tests": ["A", "D", "Discs"] if three else ["A", "Discs"],
                                                 "saves": ticks}))

    for arm in arms:
        info(arm, {M.RATE: M.GAP, M.THIRD: M.NEW, M.REPLAY: M.VISITS, M.LONG: M.EXTENSION}[arms], arms == M.THIRD)
    info("G240", [0, 240000, 246000])
    info("Live", M.GAP)
    info("Replay", M.VISITS)
    info("Main", M.EXTENSION)
    info("Run", [0, 960000, 1206000])
    return M.schedule(*([tmp_path]*6))


def sample(plan, test):
    def clip(k):
        x = np.arange(8, dtype=np.uint8)+k
        pixels = np.broadcast_to(x[:, None, None], (8, 64, 64))
        if test == "Discs":
            return M.C.Motion(pixels, 1, 2)
        ids = np.zeros((8, 16), int)
        if test == "D":
            ids[3:, :13] = 1
        return M.C.Clip(pixels, ids, np.ones((8, 16), bool))

    keys = [(arm, t) for arm, (_, saves) in plan.items() for t in saves]
    return M.C.Sample(test, 1001, 3 if test != "Discs" else -1, np.zeros((24, 64, 64), np.uint8),
                      clip(1), clip(2), {key: clip(5+8*j) for j, key in enumerate(keys)})


@pytest.mark.parametrize("arms", [M.RATE, M.THIRD, M.REPLAY, M.LONG])
def test_stages_and_gallery(tmp_path, arms):
    found, plan = make_plan(tmp_path, arms)
    assert found == arms
    spec = M.trial(arms)
    keys = [s.keys for s in spec.stages]
    if arms == M.RATE:
        assert keys[0][-2:] == [("Quarter", 240000), ("G240", 240000)]
        assert keys[1][-2:] == [("Live", 240000), ("G240", 240000)]
    elif arms == M.REPLAY:
        assert keys[1][-3:] == [("DualReplay", 245000), ("DualReplay", 246000), ("Live", 240000)]
        assert "before replay 6" in M.checkpoint(keys[0][-3])
    elif arms == M.LONG:
        assert keys[-1] == [(a, 760000) for a in ("Main", "Long", "LongSlow")]
        assert "1,000,000" in M.checkpoint(keys[-1][0])
        assert "240,000" in M.checkpoint(keys[0][1])
    else:
        assert keys[-1] == [(a, 96000) for a in ("Standard", "Reduced", "Dual")]

    tests = ("A", "D", "Discs") if arms == M.THIRD else ("A", "Discs")
    group = [sample(plan, test) for test in tests]
    if arms == M.THIRD:
        assert M.joint(group, spec.stages[-1], 7) == ["13/13"]*3
        assert M.joint(group, spec.stages[-1], 3) == ["Same targets"]*3
        assert M.third_frame(spec, group, None, -23).size == M.TRIPLE_SIZE
        rows = [(0, spec.stages[0]), (648, spec.stages[-1])]
        still, frame = M.third_still, M.third_frame
    else:
        rows = [(426*j, s) for j, s in enumerate(spec.stages)]
        still, frame = M.R.still, M.R.frame
    still(spec, [group], tmp_path/"forecast.png")
    image = np.asarray(Image.open(tmp_path/"forecast.png").convert("RGB"))
    assert image.shape[1] == 960 and (tmp_path/"forecast.png").stat().st_size < 200000
    for offset, stage in rows:
        shot = np.asarray(frame(spec, group, stage, None))
        for j, s in enumerate(group):
            y, v = (184 if arms == M.THIRD else 183)+offset+j*172, 265+j*330
            for col, key in enumerate(stage.keys, 6-len(stage.keys)):
                x, u = 116+140*col, 180+268*col
                expected = s.forecasts[key].pixels[7 if s.test == "Discs" else 6]
                np.testing.assert_array_equal(image[y:y+128:2, x:x+128:2, 1], expected)
                np.testing.assert_array_equal(shot[v:v+256:4, u:u+256:4, 1], expected)

    M.gallery(arms, spec, [group], tmp_path/"comparison.html")
    html = (tmp_path/"comparison.html").read_text()
    data = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert data["keys"] == [[a, t] for a, (_, saves) in plan.items() for t in saves]
    assert len(data["examples"][0]) == len(tests)
    for row, s in enumerate(group):
        for i, key in enumerate(data["keys"]):
            uri = data["examples"][0][row]["shots"][2+i]["image"]
            strip = np.asarray(Image.open(BytesIO(b64decode(uri))))
            np.testing.assert_array_equal(strip[:, 448:], s.forecasts[tuple(key)].pixels[-1])


def test_reject_missing_substitution(tmp_path):
    make_plan(tmp_path, M.THIRD)
    (tmp_path/"Dual"/"info.json").write_text(json.dumps({"tests": ["A", "Discs"], "saves": M.NEW}))
    with pytest.raises(ValueError, match="worlds"):
        M.schedule(*([tmp_path]*6))
