"""Viewer, deduplication, and independent eight-bit feedback checks."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from flatstrip_media import PASSES, check_feed, dashboard, image, keys


def test_shared_source_and_first_raw_only():
    for k in PASSES:
        a, b, c = keys("Speckled", 25, k)
        assert len({a, b, c}) == (1 if k == 0 else 2 if k == 1 else 3)


def test_means_round_ties_even_separately_per_frame():
    raw = np.full((1, 4, 64, 64), 48, np.uint8)
    out = raw.copy()
    for t in range(4):
        raw[0, t, 4:12, 8:16] = 100+t
        raw[0, t, 4:8, 8:16] += 1
        out[0, t, 4:12, 8:16] = (100, 102, 102, 104)[t]
    check_feed(raw, out)
    for x, y in ((48, 9), (16, 4), (10, 30)):
        bad = out.copy()
        bad[0, 0, y, x] += 1
        with pytest.raises(ValueError, match="feedback"):
            check_feed(raw, bad)


def test_compact_feedback_roundtrip():
    raw = np.random.default_rng(45601).integers(0, 256, (3, 4, 64, 64), np.uint8)
    key = keys("Off", 0, 1)[2]
    strip = np.asarray(Image.open(BytesIO(base64.b64decode(image(key, raw)))))
    assert strip.shape == (24, 192)
    for i in range(3):
        for t in range(4):
            np.testing.assert_array_equal(strip[i*8:i*8+8, 48*t:48*t+48], raw[i, t, 4:12, 8:56])


def test_assembled_scripts(tmp_path):
    dashboard(tmp_path, [], {}, {})
    page = (tmp_path/"comparison.html").read_text()
    assert "__" not in page and 'id="light"' in page and 'id="pass"' in page
    for fn in ("load", "paint", "readout", "chooseLayout", "render"):
        assert page.count("function "+fn+"(") == 1
