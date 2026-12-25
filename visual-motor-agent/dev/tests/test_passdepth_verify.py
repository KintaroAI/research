"""Task 00458. Audit feedback perturbations, reduction order and strict success criteria."""
from copy import deepcopy

import numpy as np
import pytest
import torch

import passdepth_verify as audit


def test_first_input_identity_and_later_noise_difference():
    terms = np.array([[.12, .07], [.18, .05]], np.float32)
    losses = terms.mean(1)
    ref = np.array([.12, .03], np.float32)
    audit.check_losses("Noisy", terms, losses, ref)
    with pytest.raises(ValueError, match="Initial loss"):
        audit.check_losses("Noisy", terms, losses, ref[::-1])


def test_all_ten_terms_contribute_and_first_two_must_match():
    terms = np.random.default_rng(91).random((12, 10), dtype=np.float32)
    reference = terms[0, :2].copy()
    mean = terms.mean(axis=1)
    audit.check_losses("Ten", terms, np.nextafter(mean, np.float32(1)), reference)
    with pytest.raises(AssertionError):
        audit.check_losses("Ten", terms, terms[:, :2].mean(1), reference)
    with pytest.raises(ValueError, match="first two"):
        audit.check_losses("Ten", terms, mean, reference[::-1])
    terms[5, 8] = -1
    with pytest.raises(ValueError, match="Invalid loss"):
        audit.check_losses("Ten", terms, mean, reference)


def test_second_noise_rounds_and_clips_per_pixel():
    rng = np.random.default_rng(458)
    scale = np.array([[0, 1, 25], [4, 12, 0]], np.uint8)
    first = rng.integers(256, size=(2, 3, 4, 64, 64), dtype=np.uint8)
    noise = rng.standard_normal(first.shape, dtype=np.float32)*scale[..., None, None, None]
    # Include overflow, underflow and ties in a nonzero-scale clip.
    first[0, 2, 0, 0, :4] = [10, 11, 10, 250]
    noise[0, 2, 0, 0, :4] = [.5, .5, -14, 14]
    second = np.rint(first+noise).clip(0, 255).astype(np.uint8)
    assert second[0, 2, 0, 0, :4].tolist() == [10, 12, 0, 255]
    audit.check_noise(first, noise, second, scale)
    with pytest.raises(ValueError, match="assigned scale"):
        audit.check_noise(first, noise, second, scale*2)
    bad = second.copy()
    bad[0, 2, 0, 0, 1] = 11
    with pytest.raises(ValueError, match="second input"):
        audit.check_noise(first, noise, bad, scale)
    noise[0, 0, 0, 0, 1] = .1
    with pytest.raises(ValueError, match="zero scale"):
        audit.check_noise(first, noise, second, scale)


def test_zero_noise_does_not_change_any_pixels():
    x = np.array([0, 1, 255], np.uint8).reshape(1, 1, 3)
    audit.check_noise(x, np.zeros_like(x, np.float32), x, np.zeros((1, 1), np.uint8))


def test_cpu_replay_reuses_rounded_inputs_and_original_target():
    class Model:
        def codes(self, images):
            return images

        def paint(self, code):
            return (code.double()+.6)/255

    first = np.full((1, 4, 5, 5), 10, np.uint8)
    target = np.zeros_like(first)
    costs = audit.replay_terms(Model(), first, target, 10)
    np.testing.assert_allclose(costs, ((10.6+np.arange(10))/255)**2)
    costs = audit.replay_terms(Model(), first, target, 2, (first+1, first+7))
    np.testing.assert_allclose(costs, (np.array([10.6, 17.6])/255)**2)
    with pytest.raises(ValueError, match="First CPU"):
        audit.replay_terms(Model(), first, target, 2, (first+6, first+7))


def test_strict_gain_differs_from_equality_and_filter_match():
    control = dict(gain=1, improved=False, uninterrupted=True, commands=True)
    one = dict(Control=control, Filter=dict(gain=0, uninterrupted=True))
    tests = dict.fromkeys(("0", "25"), one)
    delta = dict(win=2, loss=2)
    pairs = {"0": dict(uninterrupted=delta), "25": dict(uninterrupted=dict(win=3, loss=2))}
    conditions = {"0": dict(control, improved=True, uninterrupted=False), "25": dict(control, improved=True)}
    row = dict(conditions=conditions, numerical=True, useful=False, matches_filter=True)
    report = dict(decision=dict(Speckled=row), paired=dict(Control=dict(Speckled=pairs)))
    audit.check_decisions(report, "Speckled", tests)
    wrong = deepcopy(report)
    wrong["decision"]["Speckled"]["useful"] = True
    with pytest.raises(ValueError, match="useful"):
        audit.check_decisions(wrong, "Speckled", tests)
    tests["0"]["Control"]["gain"] = 0
    with pytest.raises(ValueError, match="gain"):
        audit.check_decisions(report, "Speckled", tests)
