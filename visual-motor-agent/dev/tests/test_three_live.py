"""The third consecutive win can authorize a shortcut, the second cannot."""
import json

import numpy as np
import pytest

import band_live as L
from tests.test_bursts_live import synthetic, tiny


def test_three_win_switch_with_interleaved_openings():
    slot = np.array([0, 0, -1, 3, 0, 3, 3, 3])
    route = np.full(len(slot), -1)
    after = route.copy()
    after[[4, 7]] = [0, 3]
    streak = np.array([1, 2, 0, 1, 0, 2, 3, 0])
    assert np.flatnonzero(L.shortcuts(slot, route, after, streak, wins=3)).tolist() == [4]
    streak[1] = 1
    with pytest.raises(ValueError, match="wins"):
        L.shortcuts(slot, route, after, streak, wins=3)


def fixture(wins):
    """Two R/N changes, then a double in R and a triple in N."""
    schedule, noise = tiny()
    old, truth, shown, forecasts = synthetic(schedule, noise)
    n = len(noise)
    duration = np.tile([32, 36, 44, 52], n//4)
    traces, predictions = {}, {}
    i = np.arange(n)
    for arm in L.ARMS:
        use = i >= 64
        if arm == "Four":
            use[:] = False
        elif wins == 3:
            # Aligned takes only the two genuine shortcuts. Shuffled
            # shortcuts on the triple and its recovery.
            use &= ((i % 32) < 4) if arm == "Aligned" else (i >= 110)
        name = "Two" if wins == 2 else "Three"
        predictions[arm] = np.where(use[:, None], forecasts[name], forecasts["Four"])
        traces[arm] = {k: np.where(use, old[name][k], v) for k, v in old["Four"].items()}
    scores = L.B.summarize(schedule, traces, truth, shown, predictions, noise, duration,
                           cutoff=64, arms_to_score=L.ARMS, decide=L.decision)
    actual = np.where(i % 32 == i % 64, L.B.D.KINDS.index("R"), L.B.D.KINDS.index("N"))
    timeline = {k: np.stack([traces[arm][k] for arm in L.ARMS])
                for k in ("route", "after", "match", "streak")}
    timeline.update(actual=actual, noise=noise)
    return timeline, scores


def test_three_cues_and_signed_comparisons(tmp_path):
    prior = tmp_path/"prior"
    prior.mkdir()
    right = np.tile(np.arange(128) % 64 >= 32, (3, 1))
    right[:, [72, 73, 110, 111]] ^= True
    right[2, [66, 98, 112, 116]] ^= True
    band = np.full((3, 128, 2, 64), 22, np.uint8)
    band[..., :32] += (~right * 16).astype(np.uint8)[..., None, None]
    band[..., 32:] += (right * 16).astype(np.uint8)[..., None, None]
    np.savez(tmp_path/"band.npz", live=band)
    old, earlier = fixture(2)
    L.extra(old, earlier, tmp_path)
    assert "comparison" not in earlier
    assert earlier["arms"]["Aligned"]["late"]["cue"]["changes"]["windows"] == 4
    (prior/"visits.json").write_text(json.dumps(earlier))
    timeline, scores = fixture(3)
    L.extra(timeline, scores, tmp_path, wins=3, prior=prior)
    json.dumps(scores, allow_nan=False)
    assert np.flatnonzero(timeline["shortcut"][1]).tolist() == [66, 98]
    assert np.flatnonzero(timeline["shortcut"][2]).tolist() == [112, 115]
    late = scores["arms"]["Aligned"]["late"]
    assert late["changes"]["shortcuts"] == late["changes"]["cue_support"] == 2
    assert late["cue"]["changes"] == dict(windows=6, wrong=0, wrong_pct=0.)
    assert late["bursts"]["2"]["cue_all_wrong"] == 1
    assert late["bursts"]["3"]["cue_both_wrong"] == 1
    assert late["bursts"]["3"]["cue_all_wrong"] == 0
    aligned = scores["comparison"]["Aligned"]
    assert aligned["saved_vs_four"]["change_frames"] == 104
    assert aligned["saved_vs_four"]["change_windows"] == 2
    assert aligned["saved_vs_two"]["change_windows"] == -2
    assert aligned["saved_vs_two"]["change_frames"] == -88
    assert aligned["saved_vs_two"]["errors"] == 48
    assert aligned["saved_vs_two"]["burst_windows"] == 5
    assert aligned["saved_vs_two"]["recovery_windows"] == 4
    shuffled = scores["comparison"]["Shuffled"]["three"]
    assert shuffled["burst_errors"] == shuffled["recovery_errors"] == 48
    assert shuffled["burst_frames"] == shuffled["recovery_frames"] == 36+44+52
    assert scores["decision"]["prefer_three"] and scores["decision"]["adoption_candidate"]
    assert not scores["decision"]["repeat"]


def test_requires_prior_and_strict_improvement(tmp_path):
    for wins, prior in [(3, None), (2, tmp_path)]:
        with pytest.raises(ValueError, match="prior"):
            L.tables(tmp_path, tmp_path, wins, prior)
    _, earlier = fixture(2)
    _, scores = fixture(3)
    rn = scores["arms"]["Aligned"]["late"]["rn"]
    rn["errors"] = scores["arms"]["Four"]["late"]["rn"]["errors"]-16
    earlier["arms"]["Aligned"]["late"]["rn"]["false_switches"] = rn["false_switches"]
    L.compare(scores, earlier)
    assert scores["decision"]["repeat"]
    assert not scores["decision"]["prefer_three"]
    assert not scores["decision"]["adoption_candidate"]
