"""Standalone CPU checks for the forecast recount. No recorded runs required."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import forecast_check as F


def test_arms_and_historical_sources(tmp_path):
    roots = F.roots_for(tmp_path, ["Eight=/archive", "QuadSecond"])
    assert roots == {"Eight": F.Path("/archive"), "QuadSecond": tmp_path}
    with pytest.raises(ValueError):
        F.roots_for(tmp_path, ["Eight", "Eight=/archive"])
    for arm, size in (("Four", 4), ("Eight", 8), ("Sixteen", 16)):
        name, module, passes, cfg = F.settings(arm)
        assert (name, module, passes) == (arm, "latent_wm", 1)
        assert cfg["clip"] == 4 and cfg["block"] == size and cfg["window"] == 24 + size
    source, module, passes, cfg = F.settings("QuadSecond")
    assert (source, module, passes, cfg["refine_steps"]) == ("Quad", "refine_wm", 2, 4)
    assert F.settings("TwoFirst")[:3] == ("Two", "refine_wm", 1)
    assert F.settings("Change")[3]["target"] == "change"


def test_long_run_reference_and_grid_variants():
    assert F.LONG_RUNS["Single"][-1] == 240000
    assert "two_blocks" not in F.settings("Single")[3]
    for arm in ("Always", "Ramp"):
        assert F.LONG_RUNS[arm] == tuple(range(10000, 120001, 10000))
        cfg = F.settings(arm)[3]
        assert cfg["span"] == 60000 and cfg["curriculum"] == arm.lower() and cfg["two_blocks"] == 0
    for arm, size in (("Coarse", 2), ("Fine", 8)):
        assert F.settings(arm)[3] == dict(F.settings("Eight")[3], grid_size=size)
    for arm in ("Mask", "Jitter"):
        assert F.settings(arm)[1:] == ("regular_wm", 1, dict(F.settings("Eight")[3], perturb=arm.lower()))


def test_missed_disc_can_have_positive_area_and_zero_candidate_distance():
    shape = (4, 2, 5)
    a = dict(e=np.arange(2), kinds=np.array(["food", "food", "poison", "poison"]),
             rad=np.array([[9., 9.], [10., 10.], [6., 6.], [5., 5.]]),
             shift=np.zeros((*shape, 2)), first=np.ones((4, 2, 2)), area=np.ones(shape),
             sq=np.full((2, 5), 4096), zero_sq=np.full((2, 5), 4 * 4096), rmse=np.ones((2, 5)),
             unique=np.array(2), spread=np.array(1.5))
    for key in ("dist", "cdist", "line_dist", "zero_dist", "along", "aside"):
        a[key] = np.zeros(shape)
    for key in ("found", "cfound", "zero_found", "straight"):
        a[key] = np.ones(shape, bool)
    for key in ("found", "cfound"):
        a[key][0] = False
    a["area"][0] = 3
    a["along"][0] = a["aside"][0] = np.nan
    meta = dict(activity=dict(unique=2, spread=1.5), next=dict(skill=.75, rmse=1, copy_rmse=2),
                held=dict(food=[.5] * 5, poison=[1.] * 5))
    result = F.measure(a, meta, 2)
    for key in ("centre", "lost", "food", "straight"):
        np.testing.assert_equal(result[key], [.5] * 5)
    np.testing.assert_equal(result["area"], [1.] * 5)
    assert np.isnan(result["turn"]).all()
    a["cfound"][0, 0, 0] = True
    with pytest.raises(AssertionError):
        F.measure(a, meta, 2)


def test_unrounded_counts_and_paired_drops():
    counts = {arm: {key: np.zeros((4, 2, 12, 2), dtype=int) for key in ("food", "centre")}
              for arm in ("Sixteen", "Eight")}
    decisions = {}
    for field in ("food", "centre"):
        counts["Eight"][field][:, :, :6] = 100
        counts["Sixteen"][field][:, :, 6] = 93
        for tick in (8, 16):
            delta = 93 / (6 * 512)
            decisions[f"Sixteen minus Eight {field} +{tick}"] = dict(
                delta=[[delta, delta]] * 4, mean=[delta] * 2, verdict="ahead", omissions=["unresolved"] + ["ahead"] * 5)
    F.compare(counts, ["Sixteen:Eight"], decisions)
    decisions["Sixteen minus Eight centre +16"]["omissions"].reverse()
    with pytest.raises(AssertionError):
        F.compare(counts, ["Sixteen:Eight"], decisions)


def test_frozen_branch_at_all_saves(tmp_path):
    first = {key: torch.zeros(1) for key in ("predictor.x", "eye.x", "hand.x")}
    for step in F.STEPS:
        state = {key: torch.ones(1) for key in first}
        if step <= 10000:
            state["predictor.x"] = first["predictor.x"]
        torch.save(dict(state=state), tmp_path / f"ckpt_{step:08d}.pt")
    F.phases(tmp_path, first, "freeze")
    torch.save(dict(state=first), tmp_path / "ckpt_00035000.pt")
    with pytest.raises(AssertionError):
        F.phases(tmp_path, first, "freeze")
