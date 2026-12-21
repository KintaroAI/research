"""CPU-only alignment checks with synthetic forecasts and explicit old-run controls."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import revisit_media as M


def setup(tmp_path, arms):
    def info(arm, ticks):
        path = tmp_path/arm
        path.mkdir()
        tests = ["A", "D", "Discs"] if arm in M.NOVEL else ["A", "Discs"]
        (path/"info.json").write_text(json.dumps({"saves": ticks, "tests": tests}))

    for arm in arms:
        if arm == "Visits":
            ticks = [0, *range(40000, 779000, 41000), 779000]
        elif arm == "VisitSlow":
            ticks = [0, 163000, 368000, 573000, 778000, 779000]
        else:
            ticks = {"SmallReplay": M.B.VISITS, "SurpriseA": M.B.GAP}.get(arm, M.B.NEW)
        info(arm, ticks)
    for arm in ("Standard", "Reduced", "Dual"):
        info(arm, M.B.NEW)
    for arm in ("Quarter", "Live"):
        info(arm, M.B.GAP)
    for arm in ("Replay", "DualReplay"):
        info(arm, M.B.VISITS)
    info("Long", M.B.EXTENSION)
    info("Run", [0, 960000, 1206000])
    return M.schedule(*([tmp_path]*8))


def example(keys, test):
    def clip(value):
        pixels = np.broadcast_to((np.arange(8, dtype=np.uint8)+value)[:, None, None], (8, 64, 64))
        if test == "Discs":
            return M.B.C.Motion(pixels, 1, 2)
        ids = np.zeros((8, 16), int)
        if test == "D":
            ids[:, :15] = 1
        return M.B.C.Clip(pixels, ids, np.ones((8, 16), bool))

    return M.B.C.Sample(test, 1001, -1 if test == "Discs" else 3, np.zeros((24, 64, 64), np.uint8),
                        clip(1), clip(2), {key: clip(5+4*k) for k, key in enumerate(keys)})


@pytest.mark.parametrize("arms", [M.PRACTICE, M.SMALL, M.SURPRISE, M.STORED])
def test_clocks_and_controls(tmp_path, arms):
    actual, plan = setup(tmp_path, arms)
    assert actual == arms
    spec = M.trial(arms)
    stages = spec.stages
    if arms == M.PRACTICE:
        assert stages[0].keys == [(a, 96000) for a in ("Standard", "Reduced", "Dual")]
        assert stages[-1].keys == [(a, 96000) for a in ("Practice", "Gentle", "Split")]
    elif arms == M.SMALL:
        assert stages[0].keys[0] == ("Quarter", 240000)
        assert stages[0].keys[1:4] == [(a, 245000) for a in ("Replay", "SmallReplay", "DualReplay")]
        assert stages[1].keys[2] == ("SmallReplay", 246000)
    elif arms == M.SURPRISE:
        assert stages[0].keys == [(a, 500) for a in ("Reduced", "Dual", "SurpriseD")]
    else:
        assert len(plan["Visits"][1]) == 21 and len(plan["VisitSlow"][1]) == 6
        assert stages[0].keys == [("Long", 760000), ("Visits", 778000), ("VisitSlow", 778000)]
        assert "before visit 10" in M.checkpoint(("VisitSlow", 163000))
        assert "after visit 25" in M.checkpoint(("Visits", 779000))

    keys = [(a, t) for a, (_, saves) in plan.items() for t in saves]
    alt = None
    if arms == M.SURPRISE:
        familiar = [k for k in keys if k[0] in ("SurpriseA", "Live")]
        alt = [[example(familiar, test) for test in ("A", "Discs")]]
        keys = [k for k in keys if k[0] in M.NOVEL]
    third = arms in (M.PRACTICE, M.SURPRISE)
    tests = ("A", "D", "Discs") if third else ("A", "Discs")
    group = [example(keys, test) for test in tests]
    M.gallery(arms, spec, [group], alt, tmp_path/"comparison.html")
    html = (tmp_path/"comparison.html").read_text()
    data = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert data["keys"] == [list(k) for k in keys]
    assert len(set(data["names"])) == len(keys)
    if arms == M.PRACTICE:
        assert "Gentle · 96,000 D ticks" in data["names"]
        assert "arm.startsWith('G')" not in html
    if alt:
        assert data["familiar"]["keys"] == [list(k) for k in familiar]
        assert len(data["familiar"]["examples"][0]) == 2
    for row, sample in enumerate(group):
        for i in data["focus"]:
            uri = data["examples"][0][row]["shots"][i+2]["image"]
            pixels = np.asarray(Image.open(BytesIO(b64decode(uri))))
            np.testing.assert_array_equal(pixels[:, 448:], sample.forecasts[keys[i]].pixels[-1])

    render = M.B.third_frame if third else M.R.frame
    for stage in stages:
        image = np.asarray(render(spec, M.views([group])[0], stage, None))
        for j, sample in enumerate(group):
            y = 265+j*330
            for col, key in enumerate(stage.keys, 6-len(stage.keys)):
                x = 180+268*col
                shot = sample.optical if key == M.REBUILT else sample.forecasts[key]
                np.testing.assert_array_equal(image[y:y+256:4, x:x+256:4, 1], shot.pixels[7 if sample.test == "Discs" else 6])


def test_missing_visit(tmp_path):
    setup(tmp_path, M.STORED)
    (tmp_path/"VisitSlow"/"info.json").write_text(json.dumps({"saves": [0, 779000], "tests": ["A", "Discs"]}))
    with pytest.raises(ValueError, match="VisitSlow"):
        M.schedule(*([tmp_path]*8))
