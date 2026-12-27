"""Task 495. Check the cue transformation and its interaction with command scores."""
import pytest
import torch

import navcenter as exp


def test_per_board_mean_includes_click_and_preserves_raw_images():
    states = [[1, 7, 1 << 19], [2, 3, 0]]
    raw = exp.navequal.contexts(states)
    before = raw.clone()
    centered = exp.center(raw)
    # The two bright squares are 106.2 levels above the mean, the other three are 70.8 below.
    expected = torch.tensor([[106.2, 106.2, -70.8, -70.8, -70.8],
                             [-70.8, -70.8, 106.2, 106.2, -70.8]])/255.
    torch.testing.assert_close(centered, expected, atol=1e-7, rtol=0)
    torch.testing.assert_close(raw, before, atol=0, rtol=0)
    with pytest.raises(ValueError):
        exp.center(raw[:, :4])


def test_shift_invariance_and_no_contrast_rescaling():
    x = torch.tensor([[.5, .25, .25, .125, .125], [0., 0., 0., 0., .5]])
    torch.testing.assert_close(exp.center(x), exp.center(x+torch.tensor([[.25], [.5]])))
    torch.testing.assert_close(exp.center(x/2), exp.center(x)/2)
    torch.testing.assert_close(exp.center(x), torch.stack([exp.center(row) for row in x]))
    torch.testing.assert_close(exp.center(torch.ones(2, 5)), torch.zeros(2, 5))


def test_disjoint_cues_drive_opposite_residuals_for_grouped_weights():
    cues = exp.center(exp.navequal.contexts([[1, 4, 0]]))
    weights = torch.arange(16).reshape(1, 4, 4).float().repeat(5, 1, 1)/16
    weights[2:4] *= -.75
    offsets = exp.trial.scores(weights, cues)-torch.eye(4)
    assert offsets[1].abs().max() > .1
    torch.testing.assert_close(offsets[0], -2*offsets[1]/3, atol=3e-7, rtol=0)
