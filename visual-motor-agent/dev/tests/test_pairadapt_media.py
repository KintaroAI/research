"""Task 00466. Matched before/after pixels and recovery of a failed reconstruction."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import paired
import pairadapt_media as media


def fixture():
    lamps = maze.strip.lights(32, 46631)[:, 0]
    start = (0, 35, 1 << 1)
    raw = paired.branches(dict(starts=np.array([start]), lights=lamps[None]))[0][:, :, :8]
    old = raw.copy()
    old[0, 1, 1, 25:32, 9:16] = 37
    history = np.stack([maze.frame(start, 0, lamps[i//2]) for i in range(24)])[None, None]
    history[0, 0, -2] = maze.frame((0, 0, 1 << 1), 4, lamps[11])
    history[0, 0, -1] = maze.frame(start, 4, lamps[11])
    frozen = history.copy()
    frozen[0, 0, -1, 17:24, 9:16] = 37
    return [(raw, old, raw), (raw, raw, old), (history, frozen, history)]


def test_errors_by_alignment_and_clicked_reset():
    data = [media.inspect(x) for x in fixture()]
    a, b = data[0]["stats"]
    assert (a["before"], a["result"], a["first"], a["all_five"]) == (5, 4, 4, 0)
    assert (b["result"], b["first"], b["all_five"]) == (5, 5, 1)
    assert data[2]["stats"][0]["resets"] == 0
    assert data[2]["stats"][1]["resets"] == 1
    assert data[0]["masks"][0, 1, 1, 1] == 1 << 6
    assert (0, 1, 1, 0) in media.examples(data)


def test_dashboard_preserves_original_offsets_and_all_history_frames():
    groups = fixture()
    d = [media.inspect(x) for x in groups]
    page = media.dashboard(groups, d)
    payload = json.loads(page.split('id="payload" type="application/json">')[1].split('</script>')[0])
    pixels = np.asarray(Image.open(BytesIO(base64.b64decode(payload["banks"][0]))))
    frames = pixels.reshape(-1, 64, 8, 64).transpose(0, 2, 1, 3).reshape(-1, 64, 64)
    assert len(frames) == 272
    for spans, arrays in zip(((0, 40, 80), (0, 120, 160), (200, 224, 248)), groups, strict=True):
        for i, arr in zip(spans, arrays, strict=True):
            raw = arr.reshape(-1, 64, 64)
            np.testing.assert_array_equal(frames[i:i+len(raw)], raw)


def test_mismatched_command_and_consequence_rejected():
    group = fixture()[0]
    group[0][0, 1, 0, :12] = group[0][0, 0, 0, :12]
    with pytest.raises(AssertionError):
        media.inspect(group)
