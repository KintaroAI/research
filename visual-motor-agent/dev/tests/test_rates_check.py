"""Task 00309. Unrounded decision limits and private archive checks."""
import numpy as np
import pytest
import torch

import rates_check as R


def arm(at, joint=86, fail=()):
    rows = {}
    for t in R.SAVES:
        good = t >= at and t not in fail
        rows[str(t)] = dict(auto=dict(joint=joint, D=80 if good else 79.99, Discs=45), passed=good)
    return dict(rows=rows)


def choose(triple, ten):
    return R.decide(dict(Triple=triple, Ten=ten, Full=arm(500), Vectors=arm(48000)))


def test_first_persistent_accounts_for_later_dips():
    score = choose(arm(500, fail=(3000, 12000)), arm(6000))
    triple = score["arms"]["Triple"]
    assert triple["first_pass"] == 500 and triple["first_persistent"] == 24000
    assert triple["later_failures"] == [3000, 12000]
    assert triple["advance"] and score["preferred"] == "Ten"


def test_ten_needs_earlier_persistence_and_no_excess_loss_at_any_required_tick():
    assert choose(arm(6000), arm(6000, 90))["preferred"] == "Triple"
    assert choose(arm(6000), arm(3000, 85))["preferred"] == "Ten"
    for t in R.REQUIRED:
        ten = arm(3000, 85)
        ten["rows"][str(t)]["auto"]["joint"] = 84.999
        assert choose(arm(6000), ten)["preferred"] == "Triple"


def test_required_scores_and_final_distance_from_full():
    result = choose(arm(24000, 76), arm(48000))
    assert result["advance"] and result["preferred"] == "Triple"
    result = choose(arm(24000, 75.999), arm(48000))
    assert not result["advance"] and result["preferred"] is None
    assert result["arms"]["Triple"]["failed"] == {"96000": ["joint_vs_Full"]}
    assert result["arms"]["Ten"]["failed"] == {"24000": ["D"]}
    assert choose(arm(500, fail=(48000,)), arm(24000))["preferred"] == "Ten"
    assert choose(arm(97000), arm(97000))["arms"]["Ten"]["first_persistent"] is None


def test_private_state_checks_mask_moments_and_clock():
    ids = np.array([1, 3], np.int64)
    base = dict(weights=torch.arange(4, dtype=torch.float32), moments=torch.ones(2, 4))
    data = dict(indices=ids, values=ids.astype(np.float32), moments=np.ones((2, 2), np.float32),
                step=np.int64(900480))
    R.state(data, 0, ids, base)
    with pytest.raises(AssertionError):
        R.state(data, 0, ids-1, base)
    with pytest.raises(AssertionError):
        R.state(data, 500, ids, base)
    data["step"] = np.int64(900949)
    R.state(data, 500, ids, base)
    data["moments"][1, 0] = -1
    with pytest.raises(ValueError):
        R.state(data, 500, ids, base)


def test_frozen_reference_rejects_changed_suffix_or_tie():
    data = {}
    for w, n in zip(R.WORLDS, (896, 896, 1024), strict=True):
        data[w+"_loss"] = np.zeros((2, n, 2), np.float32)
        data[w+"_pixels"] = np.zeros((2, n, 64, 64), np.uint8)
        data[w+"_sample"] = np.zeros((2, 1 if w == "Discs" else 2, 8, 64, 64), np.uint8)
        data[w+"_choice"] = np.zeros(n, np.uint8)
    original = {k: v[0].copy() for k, v in data.items() if not k.endswith("_choice")}
    R.verify_frozen(data, original, 0)
    data["A_loss"][0, 5, 0] = 1
    with pytest.raises(AssertionError):
        R.verify_frozen(data, original, 500)
    data["A_loss"][0, 5, 0] = 0
    data["A_choice"][5] = 1
    with pytest.raises(AssertionError):
        R.verify_frozen(data, original, 500)
