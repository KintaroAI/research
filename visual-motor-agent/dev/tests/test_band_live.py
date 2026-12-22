"""Timing and cue accounting on a short live stream with both burst lengths."""
from functools import partial
import json

import numpy as np
import pytest
import torch

import band_live as L
from shift_data import render
from tests.test_bursts_live import synthetic, tiny


def test_switch_evidence_survives_other_openings():
    match = np.array([0, 0, 0, 3, -1, 0, 3, 0, 3, 3])
    streak = np.array([1, 0, 1, 1, 0, 0, 2, 0, 3, 0])
    after = np.array([-1, -1, -1, -1, 0, 0, -1, 0, -1, 3])
    route = np.array([-1, -1, -1, -1, -1, -1, -1, 0, -1, -1])
    assert np.flatnonzero(L.shortcuts(match, route, after, streak)).tolist() == [5]
    streak[8] = 2
    with pytest.raises(ValueError, match="wins"):
        L.shortcuts(match, route, after, streak)


def test_live_criteria_are_strict_and_separate_adoption():
    def result(delay, false, errors):
        return dict(late=dict(rn=dict(false_switches=false, errors=errors),
                              changes=dict(frames=delay, latency=[4, 4])))

    arms = dict(Four=result([120, 140], 0, 80), Aligned=result([140, 60], 5, 80),
                Shuffled=result([60, 60], 7, 96))
    d = L.decision(arms)
    assert d["useful"] and not d["adoption_candidate"]
    arms["Aligned"] = result([120, 130], 6, 79)
    assert L.decision(arms)["adoption_candidate"]
    for case in (result([130, 130], 4, 60), result([60, None], 4, 60),
                 result([60, 60], 7, 80), result([60, 60], 6, 96)):
        assert not L.decision(arms | {"Aligned": case})["useful"]


def test_live_tables_with_bursts_changes_and_mismatches(tmp_path, monkeypatch):
    schedule, noise = tiny()
    old, truth, shown, forecasts = synthetic(schedule, noise)
    monkeypatch.setattr(L.B.D, "schedule", lambda: schedule)
    monkeypatch.setattr(L.B.D, "COUNTS", dict(R=64, N=64))
    monkeypatch.setattr(L.B.data, "noise", lambda: noise)
    monkeypatch.setattr(L.B, "summarize", partial(L.B.summarize, cutoff=64))
    cache = tmp_path/"cache"
    cache.mkdir()

    def pages(ids):
        return torch.from_numpy(render((ids-L.B.ALPHABET.index("m")+12).astype(int)))

    target = pages(truth)
    frozen = target.clone()
    for arm in L.ARMS:
        folder = tmp_path/"Run"/arm
        folder.mkdir(parents=True)
        trace = {k: x.copy() for k, x in old["Four"].items()}
        y = forecasts["Four"].copy()
        # Aligned accepts two wins on true changes only. Shuffled also
        # accepts them during both bursts and on the two clean recoveries.
        if arm != "Four":
            use = np.arange(len(noise)) >= 64
            if arm == "Aligned":
                use[72:82] = use[110:121] = False
            for k, x in trace.items():
                x[use] = old["Two"][k][use]
            y[use] = forecasts["Two"][use]
        pred = pages(y)
        use = trace["route"] == -1
        frozen[use] = pred[use]
        torch.save(pred, folder/"live.pt")
        tensors = {k: torch.from_numpy(x) for k, x in trace.items()}
        torch.save(tensors | {"threshold": .05}, folder/"controller.pt")

    torch.save(target, cache/"truth.pt")
    torch.save(dict(opening=target, last=target), cache/"views.pt")
    torch.save(dict(pixels=pages(shown)[:, None].expand(-1, 8, -1, -1),
                    length=torch.full((128,), 7)), cache/"stream.pt")
    torch.save(dict(prediction=frozen), cache/"default.pt")
    right = np.tile(np.arange(128) % 64 >= 32, (3, 1))
    right[2, [72, 73, 110, 111]] ^= True
    band = np.full((3, 128, 2, 64), 22, np.uint8)
    band[..., :32] += (~right * 16).astype(np.uint8)[..., None, None]
    band[..., 32:] += (right * 16).astype(np.uint8)[..., None, None]
    np.savez(cache/"band.npz", live=band)

    result = L.tables(tmp_path, cache)
    assert result == json.loads((tmp_path/"visits.json").read_text())
    assert result["decision"]["adoption_candidate"]
    four, aligned, shuffled = (result["arms"][k]["late"] for k in L.ARMS)
    assert [x["shortcuts"] for x in (four, aligned, shuffled)] == [0, 2, 6]
    assert [x["changes"]["shortcuts"] for x in (four, aligned, shuffled)] == [0, 2, 2]
    assert aligned["changes"]["mean_frames"] == 72
    assert shuffled["cue"]["rn"] == dict(windows=64, wrong=4, wrong_pct=6.25)
    assert shuffled["cue"]["noise"]["wrong_pct"] == 80
    assert shuffled["cue"]["changes"]["windows"] == 4
    assert shuffled["cue"]["following"]["windows"] == 16
    for size in ("2", "3"):
        group = shuffled["bursts"][size]
        assert group["cue_both_wrong"] == group["false_switches"] == 1
        assert group["cue_wrong"] == 2
        assert group["following"]["errors"] == 32
    with np.load(tmp_path/"timeline.npz") as t, np.load(tmp_path/"previews.npz") as p:
        assert np.array_equal(t["right"], right)
        assert np.array_equal(t["band"], band)
        assert np.array_equal(p["opening"][:, :, -2:], band[:, p["index"]])
        assert np.flatnonzero(t["shortcut"][2]).tolist() == [65, 73, 75, 97, 111, 114]
