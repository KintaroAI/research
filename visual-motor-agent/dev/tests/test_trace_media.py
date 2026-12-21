"""CPU checks on variant names, elapsed clocks and matched forecast images."""
from base64 import b64decode
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import trace_media as M


def plan(tmp_path, arms):
    for arm in arms:
        if arm == "Swap":
            ticks = list(range(10))
        elif arm == "Replay":
            ticks = [0, 40000, 81000, 122000, 163000, 204000, 245000, 246000]
        elif arm in ("Live", "Slow"):
            ticks = [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]
        elif arm == "Main":
            ticks = [0, 120000, 260000, 385000, 510000, 635000, 760000]
        else:
            ticks = [0, 500, 1000, 2000, 6000]
        (tmp_path/arm).mkdir()
        (tmp_path/arm/"info.json").write_text(json.dumps({"saves": ticks}))
    return M.schedule(tmp_path)


def sample(arm_ticks, motion):
    def clip(k):
        pixels = np.broadcast_to((np.arange(8, dtype=np.uint8)+k)[:, None, None], (8, 64, 64))
        if motion:
            return M.R.C.Motion(pixels, 1, 2)
        return M.R.C.Clip(pixels, np.zeros((8, 16), int), np.ones((8, 16), bool))

    keys = [(arm, t) for arm, times in arm_ticks.items() for t in times]
    return M.R.C.Sample("Discs" if motion else "A", 1001, -1 if motion else 3,
                        np.zeros((24, 64, 64), np.uint8), clip(1), clip(2),
                        {key: clip(8+8*i) for i, key in enumerate(keys)})


@pytest.mark.parametrize("arms", [M.SWAP, M.REPLAY, M.MEMORY, M.SAVINGS])
def test_matching_panels_and_gallery(tmp_path, arms):
    schedule = plan(tmp_path, arms)
    spec = M.trial(schedule)
    stages = spec.stages
    if arms == M.SWAP:
        assert all(stage.keys[:2] == [("Swap", 9), ("Swap", 0)] for stage in stages)
        assert [key[1] for stage in stages for key in stage.keys[2:]] == [*range(1, 9), None]
        assert stages[-1].headings[-3:] == ["Input", "Readout", "Rebuilt"]
        assert M.checkpoint(("Swap", 6)) == "Restore Block 6"
    elif arms == M.REPLAY:
        assert [key[1] for stage in stages for key in stage.keys[1:-1]] == schedule["Replay"][1:-1]
        assert M.checkpoint(("Replay", 245000)) == "Before replay 6 · 245k total"
    elif arms == M.MEMORY:
        assert [s.keys[-1] for s in stages] == [("Live", 240000), ("Slow", 240000)]
    else:
        assert [M.checkpoint(("Main", t)) for t in (0, 260000, 510000, 760000)] == [
            f"Main · {gap} away" for gap in ("240k", "500k", "750k", "1M")]
        assert stages[1].keys == [(a, 2000) for a in ("Back500", "Back750", "Back1000")]

    pair = [sample(schedule, motion) for motion in (False, True)]
    views = M.views([pair])
    assert M.REBUILT not in pair[0].forecasts
    M.R.still(spec, views, tmp_path/"figure.png")
    image = np.asarray(Image.open(tmp_path/"figure.png").convert("RGB"))
    assert image.shape[1] == 960
    for i, stage in enumerate(stages):
        frame = np.asarray(M.R.frame(spec, views[0], stage, None))
        for row, s in enumerate(pair):
            y, v = 183+426*i+172*row, 265+330*row
            for col, key in enumerate(stage.keys, 6-len(stage.keys)):
                clip = s.optical if key == M.REBUILT else s.forecasts[key]
                expected = clip.pixels[6+row]
                x, u = 116+140*col, 180+268*col
                np.testing.assert_array_equal(image[y:y+128:2, x:x+128:2, 1], expected)
                np.testing.assert_array_equal(frame[v:v+256:4, u:u+256:4, 1], expected)

    M.gallery(spec, [pair], tmp_path/"comparison.html")
    html = (tmp_path/"comparison.html").read_text()
    d = json.loads(html.split('id="data">')[1].split('</script>')[0])
    assert d["keys"] == [[a, t] for a in arms for t in schedule[a]]
    assert len(set(d["names"])) == len(d["keys"])
    for i, key in enumerate(d["keys"]):
        archive = d["examples"][0][1]["shots"][i+2]["image"]
        strip = np.asarray(Image.open(BytesIO(b64decode(archive))))
        np.testing.assert_array_equal(strip[:, 448:], pair[1].forecasts[tuple(key)].pixels[-1])


def test_rejects_wrong_variant_keys(tmp_path):
    plan(tmp_path, M.SWAP)
    (tmp_path/"Swap"/"info.json").write_text(json.dumps({"saves": [0, 1, 9]}))
    with pytest.raises(ValueError, match="Swap"):
        M.schedule(tmp_path)
