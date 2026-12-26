"""Task 00471. Check alignment and scoring using matched synthetic scale factors."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazecursor as maze
import wanscale_media as media
import wanscale_scores as scoring


def sample():
    lamps = maze.strip.lights(32, 47180)[:, 0]
    ids = np.arange(32, dtype=np.int8) % 5
    truth = np.stack([maze.frame((35, 4 if i % 2 else 35, 1 << 7), a, lamps[i]) for i, a in enumerate(ids)])[None]
    native = {"original": truth}
    for size in media.SIZES:
        factor = size//64
        native[str(size)] = truth.repeat(factor, -1).repeat(factor, -2)
    native["64"][0, 25, 57:, 49:56] = 37
    native["128"][0, 27, 114:, 98:112] = 37
    native["256"][0, 29, 232, 204] = 31
    scores, report = scoring.score(truth, ids[None], {s: native[str(s)] for s in media.SIZES})
    pooled = {"original": truth, **{k: scores[k+"_pooled"] for k in media.KEYS[1:]}}
    return ids[None], native, pooled, scores, report


def test_compare_each_pair_and_clip():
    a, native, pooled, scores, report = sample()
    groups = media.summarize(scores, report)
    assert groups["tail"][0]["pairs"] == {"64_128": [1, 1], "64_256": [1, 0], "128_256": [1, 0]}
    assert groups["tail"][-1]["values"] == {"64": 0, "128": 0, "256": 1}
    assert groups["overlap"][0]["count"] == 4
    assert media.examples(media.analyze(a, scores))["128 miss fixed"] == (0, 27)
    report["paired"]["64_128"]["tail"]["cursor"]["lost"] = 0
    with pytest.raises(ValueError, match="Unmatched table"):
        media.summarize(scores, report)


def test_gallery_table_and_native_strips_preserve_original_ids_and_pixels():
    a, native, pooled, scores, report = sample()
    info = media.analyze(a, scores)
    html = media.dashboard(native, pooled, info, media.summarize(scores, report))
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    r = d["rows"][0]
    assert r["id"] == 1 and r["actions"] == a[0, 24:].tolist()
    readout = np.asarray(Image.open(BytesIO(base64.b64decode(r["pooled"])))).reshape(4, 8, 64, 64)
    for j, k in enumerate(media.KEYS):
        np.testing.assert_array_equal(readout[j], pooled[k][0, 24:])
    for s in media.SIZES[1:]:
        frames = np.asarray(Image.open(BytesIO(base64.b64decode(r["native"+str(s)])))).reshape(8, s, s)
        np.testing.assert_array_equal(frames, native[str(s)][0, 24:])
        np.testing.assert_array_equal(media.crop(frames[5], 35), frames[5, 48*(s//64):, 44*(s//64):60*(s//64)])
    chosen = media.gallery(180, {"ex1": (12, 25), "ex2": (12, 26), "ex3": (37, 26)})
    assert len(chosen) == 32 and sorted(set(chosen)) == chosen and {12, 37}.issubset(chosen)


def test_pooling_ties_to_even_before_cursor_readout():
    native = np.full((2, 128, 128), 12, np.uint8)
    native[0, 0, :2] = 13
    native[1, 0, :2] = 15
    expected = np.full((2, 64, 64), 12, np.uint8)
    expected[1, 0, 0] = 14
    media.check_pooled(native, expected)
    expected[0, 0, 0] = 13
    with pytest.raises(AssertionError):
        media.check_pooled(native, expected)
