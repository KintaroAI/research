"""CPU checks for generated rehearsal and the previous replay comparisons."""
import numpy as np
from PIL import Image
import pytest

import joint_media as M


def test_method_labels_and_comparator(tmp_path):
    info = dict(saves=[0, 500, 3000, 6000, 12000, 24000], lr=.0000075, stride=4)
    rows = {str(t): dict(pct=dict(A=85, D=72, joint=63, Discs=51)) for t in info["saves"]}
    baseline = {k: dict(v["pct"], D=80) for k, v in rows.items()}
    summary = dict(rows=rows, baseline=baseline)
    previous = M.series(info, summary)
    assert M.schedule(previous) == "One A update per 4 D updates    /    Learning rate 0.0000075"
    assert previous.reference == "Gentle"
    for method in ("latent", "fragments", "other"):
        run = M.series(dict(info, method=method), summary)
        assert run.reference == "Replay"
        assert f"Generated rehearsal · {method}" in M.schedule(run)
        assert "1 per 4 D updates" in M.schedule(run)
        assert run.scores[3, 1]-run.gentle[3, 1] == -8
        path = tmp_path/"accuracy.png"
        M.accuracy(run, path)
        assert Image.open(path).width == 960 and path.stat().st_size < 200000


@pytest.mark.parametrize("method", ["latent", "fragments"])
def test_all_observed_and_generated_tiles(method, tmp_path, monkeypatch):
    frames = np.arange(56, dtype=np.uint8)[:, None, None]*4 + np.zeros((56, 64, 64), np.uint8)
    frames[:, 7:12, 31:48] = 254
    sample, path = tmp_path/"sample.npz", tmp_path/"dream.png"
    np.savez(sample, cue=frames[:24], generated=frames[24:])
    labels = []
    original = M.label

    def capture(draw, x, y, text, *args):
        labels.append(text)
        original(draw, x, y, text, *args)

    monkeypatch.setattr(M, "label", capture)
    M.dream(sample, path, method)
    assert ("raw patches from the last D frame" in labels[1]) == (method == "fragments")
    assert ("four blocks of eight" in labels[1]) == (method == "latent")
    image = np.asarray(Image.open(path))
    assert image.shape == (1264, 960) and path.stat().st_size < 200000
    for k, pixels in enumerate(frames):
        row, col = divmod(k, 8)
        x, y = 164+77*col, 189+152*row
        np.testing.assert_array_equal(image[y+32:y+96, x:x+64], pixels)
        if col == 7:
            np.testing.assert_array_equal(image[y:y+128, 806:934], pixels.repeat(2, 0).repeat(2, 1))


@pytest.mark.parametrize("length,dtype", [(31, np.uint8), (32, np.float32)])
def test_invalid_rehearsal(tmp_path, length, dtype):
    sample = tmp_path/"sample.npz"
    np.savez(sample, cue=np.zeros((24, 64, 64), np.uint8), generated=np.zeros((length, 64, 64), dtype))
    with pytest.raises(ValueError, match="32 generated"):
        M.dream(sample, tmp_path/"dream.png")
