"""Task 00455. Verify aligned clip indices, lit-only image changes and noise pairing."""
import numpy as np
import pytest

import cmdtexture as experiment


@pytest.mark.parametrize("arm", experiment.ARMS)
def test_batches_match_parent_and_select_every_row_once(arm):
    indices = np.arange(792)
    batches = list(experiment.batches(arm))
    use = np.concatenate([indices[group][keep] for group, keep in batches])
    np.testing.assert_array_equal(use, indices)
    n = np.concatenate([np.full(len(indices[group][keep]), len(indices[group]))
                        for group, keep in batches])
    expected = np.full(792, 64)
    if arm != "Off":
        expected[-48:] = 48
    np.testing.assert_array_equal(n, expected)


def test_uniform_command_changes_one_square_and_preserves_all_other_pixels():
    off = np.random.default_rng(11).integers(0, 256, size=(5, 4, 64, 64), dtype=np.uint8)
    before = off.copy()
    commands = np.array(list("LDRCU"), "S1")
    flat = experiment.uniform(off, commands)
    np.testing.assert_array_equal(off, before)
    for i, x in enumerate((28, 18, 38, 48, 8)):
        before[i, :, 4:12, x:x+8] = 181
    np.testing.assert_array_equal(flat, before, strict=True)
    assert abs(181-(225*48+48*16)/64) < .5
    with pytest.raises(ValueError, match="Unknown command"):
        experiment.uniform(off, np.full(5, b"?"))


def test_same_noise_is_applied_before_clipping(monkeypatch, tmp_path):
    """Match every pixel outside the command and compare the input inside the patch."""
    import manyblocks
    parent = manyblocks.samples()
    monkeypatch.setattr(experiment, "manifest", lambda *args: {})
    monkeypatch.setattr(experiment, "verified", lambda *args: None)
    from contextlib import nullcontext
    monkeypatch.setattr(experiment.np, "load", lambda *args, **kwargs: nullcontext(parent))
    data = experiment.samples(tmp_path)
    np.testing.assert_array_equal(data["Speckled_25"], parent["input_25"][792:])
    np.testing.assert_array_equal(data["Off_0"], parent["target"][:792])
    for name in ("Uniform", "Off"):
        np.testing.assert_array_equal(data[name+"_25"][:, :, 12:], data["Speckled_25"][:, :, 12:])
    i = 36
    assert data["actions"][i] == b"U"
    boxes = [data[k+"_25"][i, :, 4:12, 8:16].astype(int) for k in ("Off", "Uniform")]
    valid = (boxes[0] > 0) & (boxes[1] < 255)
    assert valid.sum() > 200
    assert ((boxes[1]-boxes[0])[valid] == 181-48).all()
