"""Task 00302. Exercise the independent CPU evidence and forecast comparisons."""
import numpy as np
import pytest
import torch

import vectors_check as C


def fixture():
    saved, predicted = {}, {}
    for world, ids in (("A", np.array([0, 384])), ("Discs", np.array([0, 7]))):
        n = ids[-1]+1
        losses = np.zeros((2, n, 2), np.float32)
        images = np.zeros((2, n, 3, 3), np.uint8)
        frames = np.broadcast_to(np.arange(8, dtype=np.uint8)[None, None, :, None, None],
                                 (2, 2, 8, 3, 3)).copy()
        frames[1] += 10
        images[:, ids] = frames[:, :, 7 if world=="Discs" else 6]
        saved[world+"_loss"] = losses
        saved[world+"_pixels"] = images
        saved[world+"_sample"] = frames[:, :1 if world=="Discs" else 2].copy()
        predicted[world] = ids, losses[:, ids].astype(float), frames
    return saved, predicted


def test_scored_horizons_and_all_sample_steps_checked_in_both_views():
    saved, predicted = fixture()
    np.testing.assert_array_equal(C.check_candidates(saved, predicted, "test"), [0., 0., 0.])
    saved["A_pixels"][0, 384, 0, 0] += 1
    assert 0 < C.check_candidates(saved, predicted, "test")[2] < 1
    saved["Discs_pixels"][1, 7] -= 1
    with pytest.raises(ValueError, match="Discs view 1"):
        C.check_candidates(saved, predicted, "test")
    saved["Discs_pixels"][1, 7] += 1
    saved["A_sample"][0, 1, 0] += 1
    with pytest.raises(ValueError, match="A view 0"):
        C.check_candidates(saved, predicted, "test")


@pytest.mark.parametrize("component", [0, 1])
def test_both_loss_terms_tolerate_rounding_but_reject_wrong_evidence(component):
    saved, predicted = fixture()
    saved["A_loss"][1, 384, component] = .00004
    C.check_candidates(saved, predicted, "test")
    saved["A_loss"][1, 384, component] = .001
    with pytest.raises(AssertionError, match="A view 1"):
        C.check_candidates(saved, predicted, "test")


def test_second_view_inherits_every_unedited_value(tmp_path, monkeypatch):
    saved, predicted = fixture()
    path = tmp_path/"test_500.npz"
    np.savez(path, **saved)
    base = torch.tensor([1., 2., 3.])

    def fake_predict(model, inputs, weights):
        torch.testing.assert_close(weights, torch.tensor([-4., 2., 6.]))
        return {k: (ids, loss[1], frames[1]) for k, (ids, loss, frames) in predicted.items()}

    monkeypatch.setattr(C, "predict_cpu", fake_predict)
    first = {k: (ids, loss[0], frames[0]) for k, (ids, loss, frames) in predicted.items()}
    C.spot_check(None, None, first, base, np.array([0, 2], np.int64),
                 np.array([-4., 6.], np.float32), path)
    torch.testing.assert_close(base, torch.tensor([1., 2., 3.]))
