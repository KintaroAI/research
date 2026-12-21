"""CPU tests for the independent width audit."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import printed_train
from printed_read import read, counts
from world.printed_world import render
import width_check as C
import width_train


def test_incident_edge_weights_against_pair_loop():
    rng = np.random.default_rng(8)
    ref = rng.integers(256, size=(65, 4, 3, 4), dtype=np.uint8)
    guess = rng.integers(256, size=ref.shape, dtype=np.uint8)
    pairs = sse = aligned = contrast = 0
    for x, y in zip(ref.astype(int).reshape(-1, 3, 4), guess.astype(int).reshape(-1, 3, 4), strict=True):
        for i, j in np.ndindex(x.shape):
            for a, b in ((i+1, j), (i, j+1)):
                if a == 3 or b == 4 or abs(x[i, j]-x[a, b]) < 32:
                    continue
                pairs += 1
                sse += (x[i, j]-y[i, j])**2 + (x[a, b]-y[a, b])**2
                aligned += np.sign(x[i, j]-x[a, b])*(y[i, j]-y[a, b])
                contrast += abs(x[i, j]-x[a, b])
    result = C.edges(ref, guess)
    assert result["pairs"] == pairs and result["edge_pixels"] == 2*pairs
    assert result["edge_sse"] == sse and result["edge_rmse"] == math.sqrt(sse/(2*pairs))
    assert (result["contrast"], result["aligned"]) == (contrast, aligned)
    assert result["contrast_pct"] == 100*aligned/contrast
    assert result["sse"] == ((ref.astype(int)-guess)**2).sum()
    assert (result["clips"], result["frames"], result["pixels"]) == (65, 260, ref.size)


def test_edge_threshold_sign_and_repeated_endpoints():
    x = np.tile(np.uint8([0, 31, 63, 31]), (1, 4, 1, 1))
    y = np.tile(np.uint8([0, 31, 95, 31]), (1, 4, 1, 1))
    report = C.edges(x, y)
    assert report["pairs"] == 8 and report["edge_sse"] == 8*32**2
    assert report["contrast_pct"] == 200
    assert C.edges(x, 255-x)["contrast_pct"] == -100
    with pytest.raises(ValueError):
        C.edges(x, y.astype(float))
    with pytest.raises(ValueError):
        C.edges(x*0, y)


def test_paper_character_and_offset_checks(tmp_path):
    labels = np.arange(65)
    frames = C.pages(labels)
    np.testing.assert_array_equal(frames, render(labels, 16), strict=True)
    frames[1::4] = C.BACKGROUND
    frames[2::4] //= 2
    assert C.counts(frames, labels) == counts(labels, *read(frames, labels, 16))
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"test")
    # The network emits only clip slot zero. Verify phase-specific coverage
    # even when the last clip is incomplete, and include blank-page controls.
    def first_only(x):
        x[:, 1:] = C.BACKGROUND/255.
        return x
    net = SimpleNamespace(eye=torch.nn.Identity(), hand=first_only)
    text, quality = C.lettering(net, labels, checkpoint)
    assert not text["text_pass"] and text["codec_paper_false_marks"] == 0
    assert [r["correct"] for r in text["prose"]["by_clip_offset"]] == [17, 16, 16, 16]
    assert text["balanced"]["clear_accuracy"] == .25
    assert quality["clips"] == 17


def test_draws_and_first_step_match_frozen_forward():
    starts = C.draws()
    np.testing.assert_array_equal(starts, printed_train.draws(), strict=True)
    assert starts.size == 1920000 and np.all(starts//500 == (starts+3)//500)
    inputs = np.random.default_rng(12).integers(256, size=(3, 16, 4, 64, 64), dtype=np.uint8)
    inputs[0] = 0
    net = width_train.model(16, "cpu").eval().requires_grad_(False)
    with torch.inference_mode():
        x = torch.from_numpy(inputs.reshape(48, 4, 64, 64))
        expected = printed_train.objective(net.paint(net.codes(x)), x.float()/255).numpy()
    np.testing.assert_allclose(C.initial_loss(net.cfg, inputs), expected, rtol=2.e-6)


def test_optional_logs_detect_missing_step_and_wrong_values(tmp_path):
    path = tmp_path / "train.log"
    loss = np.full((2000, 3), .01, np.float32)
    C.log_check(path, loss, "32 ")
    path.write_text("32 1000 [0.01 0.01 0.01] 3 seconds\n")
    with pytest.raises(ValueError):
        C.log_check(path, loss, "32 ")
    path.write_text(path.read_text()+"32 2000 [1.e-2 0.01 0.01] 6 seconds\n")
    C.log_check(path, loss, "32 ")
    loss[0] = 0
    with pytest.raises(AssertionError):
        C.log_check(path, loss, "32 ")


def test_choose_smallest_passing_within_ten_percent():
    rows = {str(w): dict(mean_edge_rmse=e, passed=w != 16) for w, e in zip(
        C.WIDTHS, (1, 11, 10, 10), strict=True)}
    assert C.selection(rows) == dict(passing=[32, 64, 128], best=64, within_10pct=[32, 64, 128], recommended=32)
    rows["32"]["mean_edge_rmse"] += .001
    assert C.selection(rows)["recommended"] == 64
    for row in rows.values():
        row["passed"] = False
    assert C.selection(rows) == dict(passing=[], best=None, within_10pct=[], recommended=None)
