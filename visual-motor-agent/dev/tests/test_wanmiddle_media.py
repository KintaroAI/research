"""Task 00472. Matched 3× boards, strict scores and native crops."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import wanmiddle_media as media
import wanscale_scores as scoring


def sample():
    lamps = maze.strip.lights(32, 47280)[:, 0]
    ids = np.arange(32, dtype=np.int8) % 5
    truth = np.stack([maze.frame((35, 4 if i % 2 else 35, 1 << 7), a, lamps[i]) for i, a in enumerate(ids)])[None]
    native = {"original": truth}
    for size in media.SIZES:
        m = int(size)//64
        native[size] = truth.repeat(m, -1).repeat(m, -2)
    for k, t in (("128", 25), ("192", 27), ("256", 1)):
        native[k][0, t, 57*(int(k)//64):, 49*(int(k)//64):56*(int(k)//64)] = 37
    raw = {int(k): native[k] for k in media.SIZES}
    scores, report = scoring.score(truth, ids[None], raw)
    pooled = {"original": truth, **{k: scores[k+"_pooled"] for k in media.SIZES}}
    return ids[None], native, pooled, scores, report


def test_middle_gain_loss_and_extra_context():
    a, _, _, scores, report = sample()
    groups = media.summarize(scores, report)
    assert groups["tail"][0]["pairs"]["128_192"] == [1, 1]
    assert groups["tail"][-1]["values"]["256"] == 1 and groups["all"][-1]["values"]["256"] == 0
    v = media.analyze(a, scores)
    assert media.examples(v)["192 miss fixed"] == (0, 27)
    assert media.examples(v)["128 miss fixed"] == (0, 25)
    report["paired"]["128_192"]["tail"]["cursor"]["lost"] = 0
    with pytest.raises(ValueError, match="Unmatched"):
        media.summarize(scores, report)


def test_dashboard_native_and_averaged_frames():
    a, native, pooled, scores, report = sample()
    info = media.analyze(a, scores)
    html = media.dashboard(native, pooled, info, media.summarize(scores, report))
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    row = d["rows"][0]
    readout = np.asarray(Image.open(BytesIO(base64.b64decode(row["pooled"])))).reshape(5, 8, 64, 64)
    for i, key in enumerate(media.KEYS):
        np.testing.assert_array_equal(readout[i], pooled[key][0, 24:])
    frames = np.asarray(Image.open(BytesIO(base64.b64decode(row["native192"])))).reshape(8, 192, 192)
    np.testing.assert_array_equal(frames, native["192"][0, 24:])
    assert row["192"]["cursor"][3] == -1
    pooled["192"][0, 25, 60, 52] += 1
    with pytest.raises(AssertionError):
        media.strips(native, pooled, 0)


def test_zoom_coordinates_at_every_scale():
    _, native, _, _, _ = sample()
    for image in native.values():
        s = image.shape[-1]//64
        np.testing.assert_array_equal(media.crop(image[0, 30], 35), image[0, 30, 52*s:, 46*s:58*s])
        np.testing.assert_array_equal(media.detail(image[0, 30], 0, 3), image[0, 30, :12*s, :12*s])
