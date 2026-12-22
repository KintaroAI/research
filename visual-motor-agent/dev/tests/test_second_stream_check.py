"""Task 00331. Reconstructed prefixes, fixed gating and paired verdict."""
import json

import numpy as np
import pytest

import second_stream_check as C


def test_paused_update_never_hides_a_committed_key():
    chosen = np.array([0, 1, 1, 1, 0], np.uint8)
    held = np.array([False, True, False, False, False])
    features = np.arange(1., 6.)[:, None]
    sums, counts = C.committed(iter(features), chosen, held, 1, (0, 39, 40, 42))
    np.testing.assert_array_equal(sums[..., 0], [[0, 0, 0], [1, 0, 0], [1, 3, 0], [6, 7, 0]])
    np.testing.assert_array_equal(counts[-1], [2, 2, 0])
    arms = C.masks(chosen)
    np.testing.assert_array_equal(arms["All"], chosen)
    np.testing.assert_array_equal(arms["Steady"], [0, 3, 3, 3, 3])
    with pytest.raises(ValueError):
        C.committed(iter(features), chosen[:-1], held[:-1], 1, (0, 41))


def test_common_stops_before_first_skipped_window_and_checks_measurements(tmp_path):
    choices = np.zeros(750, np.uint8)
    choices[495:] = 1
    writes = C.masks(choices)
    states, costs = {}, {}
    for arm, slots in writes.items():
        d = tmp_path/arm
        d.mkdir()
        costs[arm] = slots.astype(np.float32)
        states[arm] = {t: (slots[:C.O.updates(t)],) for t in (0, 500)}
        for t in (0, 500):
            np.savez(d/f"test_{t}.npz", sample=slots[:C.O.updates(t)])
    args = tmp_path, writes, states, costs
    assert C.common(*args) == dict(All_Steady=533)
    costs["All"][494] = 9
    with pytest.raises(AssertionError):
        C.common(*args)
    costs["All"][494] = 0
    np.savez(tmp_path/"Steady"/"test_500.npz", sample=choices[:462])
    with pytest.raises(AssertionError):
        C.common(*args)


def test_separate_training_skips_from_router_choices_and_validate_seed(tmp_path):
    folder = tmp_path/"Steady"
    folder.mkdir()
    selector = dict(chosen=np.array([0, 1, 1], np.uint8))
    written = C.masks(selector["chosen"])["Steady"]
    costs = np.array([[.1, .2], [-1., -1.], [-1., -1.]], np.float32)
    np.savez(folder/"selection.npz", **selector)
    np.savez(folder/"training.npz", chosen=written, losses=costs,
             sha256=np.frombuffer(bytes.fromhex(C.FRAMES), np.uint8))
    info = dict(arm="Steady", source={}, seed=321, saves=C.O.SAVES,
                model={}, base_sha256=C.F.SHA256, prior_updates=900480,
                private=15808, shared=2683392, rate="Ten", lr=.0003,
                torch="v", cuda="v", device="NVIDIA GeForce RTX 3090")
    args = folder, selector, written, {}, {}, "Ten", .0003
    path = folder/"info.json"
    path.write_text(json.dumps(info))
    saved, device = C.trace(*args)
    np.testing.assert_array_equal(saved, costs)
    assert device == info["device"]
    np.savez(folder/"selection.npz", chosen=written)
    with pytest.raises(AssertionError):
        C.trace(*args)
    np.savez(folder/"selection.npz", **selector)
    path.write_text(json.dumps(dict(info, seed=324)))
    with pytest.raises(ValueError):
        C.trace(*args)


def test_pair_accepts_another_gpu_model_but_must_match():
    devices = dict(All="NVIDIA GeForce RTX 4090", Steady="NVIDIA GeForce RTX 4090")
    assert C.paired_device(devices) == devices["All"]
    with pytest.raises(ValueError):
        C.paired_device(dict(devices, Steady="NVIDIA GeForce RTX 3090"))
    with pytest.raises(ValueError):
        C.paired_device(dict(All="", Steady=""))


def test_second_recording_requires_all_late_passes_and_two_points():
    arms = dict(All=dict(mean_d=79, mean_joint=70),
                Steady=dict(mean_d=81, mean_joint=69, advance=True))
    result = C.decision(arms, {}, "Ten")
    assert result["advance"] and result["gaps"]["All"] == dict(mean_d=2, mean_joint=-1)
    arms["All"]["mean_d"] += .01
    assert not C.decision(arms, {}, "Ten")["advance"]
    arms["Steady"].update(mean_d=83, advance=False)
    assert not C.decision(arms, {}, "Ten")["advance"]
