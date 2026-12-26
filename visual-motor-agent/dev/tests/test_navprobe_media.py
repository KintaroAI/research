"""Saved comparisons must retain all native 64 × 64 images and exact captions."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import navprobe_media as media


def fixture(out, steps=4):
    meta = dict(title="Route choice", subtitle="Shared layouts", number=472,
                examples=[dict(label=f"Maze {k}", description="From a real start.") for k in range(3)],
                notes=["All held layouts."], metrics=[[f"Score {k}", str(k)] for k in range(5)])
    (out/"presentation.json").write_text(json.dumps(meta))
    pixels = np.random.default_rng(470).integers(256, size=(3, steps, 3, 64, 64), dtype=np.uint8)
    captions = np.full((3, steps, 3), "Frame", "U48")
    text = np.full((3, steps), "Direction", "U60")
    captions[1, 1, 2] = "</script> & θ"
    text[0, 1] = "Left · selected · 1.12"
    text[1, 1] = "Unselected"
    data = dict(images=pixels, captions=captions, text=text)
    np.savez(out/"presentation.npz", **data)
    return data


def test_native_pixels_and_user_text_are_preserved(tmp_path):
    raw = fixture(tmp_path, 32)
    page, pixels = media.read(tmp_path)
    assert page["focus"] == [1, 0, 0]
    html = media.dashboard(page, pixels)
    assert html == media.dashboard(page, pixels)
    payload = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
    np.testing.assert_array_equal(payload["captions"], raw["captions"])
    np.testing.assert_array_equal(payload["text"], raw["text"])
    for i, value in enumerate(payload["images"]):
        flat = np.asarray(Image.open(BytesIO(base64.b64decode(value))))
        restored = flat.reshape(32, 64, 3, 64).transpose(0, 2, 1, 3)
        np.testing.assert_array_equal(restored, pixels[i])


def test_chart_features_selected_row_and_video_starts_at_first_step(tmp_path):
    fixture(tmp_path)
    page, pixels = media.read(tmp_path)
    out = tmp_path/"figure.png"
    media.save_chart(media.chart(page, pixels).image, out)
    assert out.stat().st_size < 200000
    png = np.asarray(Image.open(out).convert("RGB"))
    assert png.shape[1] == 960
    y = 151+44*len(page["metrics"])+51
    np.testing.assert_array_equal(png[y:y+128:2, 112:240:2, 0], pixels[0, 1, 0])
    scene, count = next(media.story(page, pixels))
    assert count > 0
    for j, x in enumerate(media.CENTERS):
        np.testing.assert_array_equal(np.asarray(scene.image)[177:497:5, x-160:x+160:5, 0], pixels[0, 0, j])


@pytest.mark.parametrize("key", ["images", "captions", "text"])
def test_incomplete_or_misaligned_frames_rejected(tmp_path, key):
    data = fixture(tmp_path)
    data[key] = data[key][:, :-1]
    np.savez(tmp_path/"presentation.npz", **data)
    with pytest.raises(ValueError):
        media.read(tmp_path)


def test_long_labels_wrap_within_the_pixel_budget():
    for text in ("Wall attempts over all legal neighbors", "X"*50):
        rows = media.lines(text, 105, 16, True)
        assert "".join(rows).replace(" ", "") == text.replace(" ", "")
        assert all(media.font(16, True).getlength(row) <= 105 for row in rows)
