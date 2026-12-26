"""The visual comparison must preserve each input and each decoded frame exactly."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import eight
import wanboard_media as m


def sample(length=32):
    data, frames = eight.demonstrations(length*3)
    raw = frames[24:].reshape(3, length, 64, 64)
    return dict(actions=data["actions"].reshape(3, length), target=raw, source=raw.copy(),
                Moving=raw.copy(), Wan=raw.copy())


def test_brightest_can_still_be_dim_and_a_tie_is_not_a_command():
    items = sample()
    for t, level in ((24, 114), (25, 115)):
        x = 8+10*int(items["actions"][0, t])
        items["Wan"][0, t, 4:12, x:x+8] = level
    items["Wan"][1, 26, 4:12] = 225
    items["Moving"][2, 2, 16:] = 0
    metrics = m.analyze(items)
    assert metrics["Wan"]["call"][0, 24] == -2
    assert metrics["Wan"]["call"][0, 25] == items["actions"][0, 25]
    assert metrics["Wan"]["call"][1, 26] == -1
    assert metrics["Moving"]["cursor"][2, 2] == -1
    assert m.summarize(items, metrics, 24)["Wan"] == dict(n=3, board=3, call=1, winner=2, joint=1)
    assert m.summarize(items, metrics, 24)["Moving"]["joint"] == 3
    assert m.summarize(items, metrics, 0)["Moving"]["joint"] == 2
    assert m.pick(items, metrics) == [(2, 2, "Moving board error"), (0, 24, "Wan command error")]


def test_saved_panels_are_native_pixels_and_ordered():
    records, scores, issues = {}, {}, {}
    for name in m.CASES:
        items = sample(32 if name == "Warm" else 4)
        if name == "Noisy":
            items["source"] ^= 3
        items["Wan"][1, -2, 16:] = 0
        metrics = m.analyze(items)
        scores[name] = m.summarize(items, metrics, 24 if name == "Warm" else 0)
        issues[name] = m.pick(items, metrics)
        records[name] = {i: m.record(name, i, items, metrics) for i in range(3)}
    html = m.dashboard(records, scores, issues)
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    for name, group in records.items():
        for i, row in group.items():
            atlas = d["rows"][name][str(i)]["images"]
            assert ("source" in atlas) == (name == "Noisy")
            for k, b64 in atlas.items():
                arr = np.array(Image.open(BytesIO(base64.b64decode(b64)))).reshape(-1, 64, 64)
                np.testing.assert_array_equal(arr, row["images"][k], strict=True)
    example, offset = m.figure_case(records, issues)
    assert example["index"] == 1 and offset == 28
    assert m.timing(example, 23) == "History 24 / 24"
    assert m.timing(example, 24) == "Future +1 / 8"
    assert m.timing(example, 31) == "Future +8 / 8"
    assert m.still(example, offset).image.width == 960
    assert m.scene(example, offset).image.size == (1280, 720)


def test_misaligned_actions_rejected():
    items = sample(4)
    items["actions"][0, 3] = (items["actions"][0, 3]+1) % 5
    with pytest.raises(ValueError, match="Reference"):
        m.analyze(items)
