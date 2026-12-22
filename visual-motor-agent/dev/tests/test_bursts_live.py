"""Synthetic timing and live scoring with complete two- and three-window bursts."""
from functools import partial
import json

import numpy as np
import pytest
import torch

import bursts_live as B
from shift_data import render


def synthetic(schedule, noise):
    """A perfect spare and default, with one strict win on each wrong selection."""
    n = len(noise)
    kinds = np.repeat([r["kind"] for r in schedule], [r["stop"]-r["start"] for r in schedule])
    expected = np.select([kinds == "N", kinds == "S"], [0, 3], -1).astype(np.int8)
    m, letter_n = (B.ALPHABET.index(k) for k in "mn")
    y = np.tile(np.where(np.arange(n) % 2, m, letter_n)[:, None], (1, 16)).astype(np.uint8)
    displayed = y.copy()
    displayed[noise] = m+letter_n-y[noise]
    traces, predictions = {}, {}
    for arm, required in B.data.REQUIRED.items():
        route = expected.copy()
        after = expected.copy()
        assigned = expected.copy()
        assigned[noise] = -1-expected[noise]
        streak = np.zeros(n, dtype=np.int8)
        match = expected.copy()
        match[kinds == "R"] = 0
        previous = None
        for row in schedule:
            k, a = row["kind"], row["start"]
            if k not in ("R", "N"):
                continue
            if previous is not None and previous != k:
                route[a:a+required] = -1-expected[a]
                after[a:a+required-1] = -1-expected[a]
                streak[a:a+required-1] = np.arange(1, required)
            previous = k
        for a, b in B.spans(noise):
            streak[a:min(a+required-1,b)] = np.arange(1, min(required, b-a+1))
            if b-a >= required:
                route[a+required:b+required] = -1-expected[a]
                after[a+required-1:b+required-1] = -1-expected[a]
                streak[b:b+required-1] = np.arange(1, required)
        predictions[arm] = np.where((route == expected)[:,None], y, m+letter_n-y).astype(np.uint8)
        traces[arm] = dict(route=route, after=after, learnslot=assigned, streak=streak, match=match,
                           probe=(route != after) | (streak > 0), event=np.full_like(route, -1),
                           loss=np.zeros(n, np.float32))
    return traces, y, displayed, predictions


def test_actual_schedule_splits_transition_and_burst_costs():
    visits, noise = B.D.schedule(), B.data.noise()
    duration = np.full(len(noise), 36, np.int64)
    result = B.summarize(visits, *synthetic(visits, noise), noise, duration)
    json.dumps(result, allow_nan=False)
    for arm, required in B.data.REQUIRED.items():
        late = result["arms"][arm]["late"]
        assert late["changes"]["latency"] == [required]*11
        assert late["changes"]["frames"] == [36*required]*11
        assert late["changes"]["within_100_windows"] == 11
        assert late["changes"]["within_100_frames"] == (11 if required <= 2 else 0)
        total = 11*required
        for size, counts in ((2, {"R":22,"N":43}), (3, {"R":20,"N":45})):
            group = late["bursts"][str(size)]
            wrong = size if size >= required else 0
            assert group["count"] == 65 and group["by_kind"] == counts
            assert group["false_switches"] == (65 if wrong else 0)
            assert group["latency"] == [wrong]*65 and group["frames"] == [36*wrong]*65
            assert group["clean_latency"] == [required if wrong else 0]*65
            assert group["wrong_frames"] == 65*wrong*36
            assert group["misleading"]["windows"] == 65*size
            assert group["following"]["windows"] == 65*8
            assert group["errors"] == 65*wrong*16
            total += 65*wrong
        assert late["rn"]["errors"] == 16*total
        assert late["rn"]["missed_assignments"] == 221
        assert late["rn"]["extra_assignments"] == 104
    assert result["decision"]["ranking"] == ["Four", "Three", "One", "Two"]
    assert result["decision"]["vs_two"]["Four"]["passed"]
    assert not result["decision"]["vs_two"]["Four"]["within_100_frames"]
    assert not result["decision"]["vs_two"]["Three"]["reduced"]


def tiny():
    schedule = [dict(kind=k, start=32*i, stop=32*i+32) for i,k in enumerate("RNRN")]
    noise = np.zeros(128, bool)
    noise[72:74] = noise[110:113] = True
    return schedule, noise


def test_variable_frames_through_decision_exclude_the_next_prediction():
    visits, noise = tiny()
    duration = np.full(128, 32, np.int64)
    duration[64:68] = [32, 36, 32, 52]
    duration[72:76] = [52, 44, 36, 32]
    result = B.summarize(visits, *synthetic(visits, noise), noise, duration, cutoff=64)
    assert result["arms"]["Three"]["late"]["changes"]["frames"] == [100, 96]
    assert result["arms"]["Three"]["late"]["changes"]["within_100_frames"] == 2
    first = result["arms"]["One"]["late"]["bursts"]["2"]
    assert first["frames"] == [44+36] and first["clean_frames"] == [36]
    assert result["arms"]["Two"]["late"]["bursts"]["2"]["frames"] == [36+32]
    noise[80:82] = True
    with pytest.raises(ValueError, match="spacing"):
        B.summarize(visits, *synthetic(visits, noise), noise, duration, cutoff=64)


def test_four_arm_previews_and_chronological_timeline(tmp_path, monkeypatch):
    visits, noise = tiny()
    traces, truth, displayed, predictions = synthetic(visits, noise)
    monkeypatch.setattr(B.D, "schedule", lambda: visits)
    monkeypatch.setattr(B.D, "COUNTS", dict(R=64, N=64))
    monkeypatch.setattr(B.data, "noise", lambda: noise)
    monkeypatch.setattr(B, "summarize", partial(B.summarize, cutoff=64))
    cache = tmp_path/"cache"
    cache.mkdir()

    def pages(ids):
        return torch.from_numpy(render((ids-B.ALPHABET.index("m")+12).astype(int)))

    y = pages(truth)
    frozen = y.clone()
    for arm in B.data.ARMS:
        folder = tmp_path/"Run"/arm
        folder.mkdir(parents=True)
        trace = {k: torch.from_numpy(x) for k, x in traces[arm].items()}
        prediction = pages(predictions[arm])
        mask = trace["route"] == -1
        frozen[mask] = prediction[mask]
        torch.save(prediction, folder/"live.pt")
        torch.save(trace | {"threshold": .05}, folder/"controller.pt")
    torch.save(y, cache/"truth.pt")
    torch.save(dict(opening=y, last=y), cache/"views.pt")
    torch.save(dict(pixels=pages(displayed)[:,None].expand(-1,8,-1,-1),
                    length=torch.full((128,), 7)), cache/"stream.pt")
    torch.save(dict(prediction=frozen), cache/"default.pt")
    assert B.tables(tmp_path, cache) == B.tables(tmp_path, cache)
    with np.load(tmp_path/"timeline.npz") as t, np.load(tmp_path/"previews.npz") as p:
        assert t["route"].shape == (4,128) and np.all(t["duration"] == 36)
        assert t["hits"][:,74].tolist() == [0,0,16,16]
        assert p["prediction"].shape == p["target"].shape == (4,len(p["index"]),64,64)
        for a,b in B.spans(noise):
            assert set(range(a,b+8)) <= set(p["index"])
