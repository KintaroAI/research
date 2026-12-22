"""Task 00287. Check switching costs and update membership independently of the models."""
import json
from functools import partial

import numpy as np
import pytest
import torch

import confirm_live as C
from shift_data import render


def synthetic(schedule, noise):
    """Exact rule predictions on each intended path, every wrong path inverted."""
    n = len(noise)
    kinds = np.repeat([v["kind"] for v in schedule], [v["stop"]-v["start"] for v in schedule])
    target = np.full(n, -1, np.int8)
    target[kinds == "N"] = 0
    target[kinds == "S"] = 3
    m, letter_n = (C.ALPHABET.index(k) for k in "mn")
    y = np.tile(np.where(np.arange(n) % 2, m, letter_n)[:,None], (1,16)).astype(np.uint8)
    displayed = y.copy()
    displayed[noise] = m+letter_n-y[noise]
    traces, predictions = {}, {}
    for j,arm in enumerate(C.data.ARMS):
        route = target.copy()
        after = route.copy()
        assigned = route.copy()
        event = np.full(n,-1,np.int8)
        match = route.copy()
        match[kinds == "R"] = 0
        streak = np.zeros(n,np.int8)
        prev = None
        for row in schedule:
            k,a = row["kind"],row["start"]
            if k not in ("R","N"):
                continue
            if prev is not None and prev != k:
                route[a:a+j+1] = -1-target[a]
                if j:
                    after[a] = route[a]
                    streak[a] = 1
            prev = k
        # Recruitment in the middle of a four-example group.
        i = np.flatnonzero(kinds == "N")[0]
        event[i+1] = 0
        route[i:i+2] = match[i-2:i+2] = -1
        after[i], after[i+1] = -1, 0
        streak[i:i+2] = 0
        assigned[i-2:i] = 0
        assigned[noise] = -1-target[noise]
        if j == 0:
            after[noise] = -1-target[noise]
            route[np.flatnonzero(noise)+1] = after[noise]
        else:
            streak[noise] = 1
        hit = route == target
        predictions[arm] = np.where(hit[:,None], y, m+letter_n-y).astype(np.uint8)
        traces[arm] = dict(route=route, match=match, event=event, after=after, learnslot=assigned,
                           streak=streak, loss=np.zeros(n,np.float32), probe=(after!=route)|(streak>0))
    return traces, y, displayed, predictions


def test_real_schedule_separates_switch_cost_from_isolated_mistakes():
    schedule, noise = C.D.schedule(), C.data.noise()
    result = C.summarize(schedule, *synthetic(schedule, noise), noise)
    json.dumps(result, allow_nan=False)
    for j,arm in enumerate(C.data.ARMS):
        all_ = result["arms"][arm]
        assert result["events"][arm][0]["trigger_kinds"] == ["R","R","N","N"]
        assert all_["early"]["all"]["extra_assignments"] == 2
        late = all_["late"]
        assert late["rn"]["windows"] == 10414+22094
        assert late["changes"]["latency"] == [1+j]*11
        assert late["changes"]["first"]["errors"] == 176
        assert late["changes"]["second"]["errors"] == j*176
        assert late["repeats"]["latency"] == [0]*4
        assert late["s_returns"]["latency"] == [0]*8
        assert late["all"]["false_after_clean"] == 0
        assert late["all"]["false_after_noise"] == 325*(1-j)
        assert late["rn"]["errors"] == 176*(1+j)+5200*(1-j)
        assert late["rn"]["displayed_errors"] == late["rn"]["errors"]+5200
        assert late["noise"]["errors"] == 0
        assert late["noise"]["extra_assignments"] == 104
        assert late["noise"]["missed_assignments"] == 221
        assert late["after_noise"]["1"]["wrong_routes"] == 325*(1-j)
        assert late["after_noise"]["1"]["kinds"]["R"]["errors"] == 104*(1-j)*16
        assert late["after_noise"]["2"]["wrong_routes"] == 0
        assert late["after_noise"]["8"]["windows"] == 325
        slot = all_["queues"]["0"]
        assert slot["assigned"] == 24000+2+104-221
        assert slot["trained_wrong_source"] == 106
        assert slot["trained_displayed_reversals"] == 104
        assert slot["pending"] == [59702]
    assert result["decision"] == dict(false_reduction_pct=100, reduced=True, within_two=True,
                                      fewer_errors=True, errors_saved=5024, extra_transition_errors=176,
                                      assignments_saved=0, assignments_improved=False, passed=True)


def tiny():
    schedule = [dict(kind=k,start=32*i,stop=32*i+32) for i,k in enumerate("RNSRN")]
    noise = np.zeros(160,bool)
    noise[[105,114,143]] = True
    return schedule, noise


def test_delayed_or_missing_recovery_fails_and_misleading_labels_are_checked():
    schedule, noise = tiny()
    traces,y,displayed,preds = synthetic(schedule,noise)
    traces["Two"]["route"][98] = 0
    traces["Two"]["route"][128:] = -1
    result = C.summarize(schedule,traces,y,displayed,preds,noise,cutoff=96)
    assert result["arms"]["Two"]["late"]["changes"]["latency"] == [3,None]
    assert not result["decision"]["within_two"] and not result["decision"]["passed"]
    with pytest.raises(ValueError, match="reversals"):
        C.summarize(schedule,traces,y,y,preds,noise,cutoff=96)
    noise[106] = True
    with pytest.raises(ValueError, match="separation"):
        C.summarize(schedule,traces,y,displayed,preds,noise,cutoff=96)


def test_exact_ninety_percent_requirement_and_clean_feedback_revisions():
    schedule, noise = tiny()
    traces,y,displayed,preds = synthetic(schedule,noise)
    traces["Two"]["after"][101] = 0
    result = C.summarize(schedule,traces,y,displayed,preds,noise,cutoff=96)
    two = result["arms"]["Two"]["late"]
    assert two["ordinary"]["false_switches"] == two["all"]["false_after_clean"] == 1
    assert not result["decision"]["reduced"]
    result["arms"]["One"]["late"]["all"]["false_switches"] = 10
    assert C.decision(result["arms"])["reduced"]


def test_cpu_tables_and_video_preserve_truth_and_displayed_feedback(tmp_path, monkeypatch):
    schedule, noise = tiny()
    traces, y, displayed, preds = synthetic(schedule,noise)
    monkeypatch.setattr(C.D, "schedule", lambda:schedule)
    monkeypatch.setattr(C.D, "COUNTS", dict(R=64,N=64,S=32))
    monkeypatch.setattr(C.data, "noise", lambda:noise)
    monkeypatch.setattr(C, "summarize", partial(C.summarize, cutoff=96))
    cache = tmp_path/"cache"
    cache.mkdir()
    def pages(ids):
        return torch.from_numpy(render((ids-C.ALPHABET.index("m")+12).astype(int)))
    truth = pages(y)
    target = pages(displayed)
    frozen = np.where((np.arange(len(y))//32 == 1)[:,None] | (np.arange(len(y))[:,None] >= 128),
                      C.ALPHABET.index("m")+C.ALPHABET.index("n")-y, y)
    torch.save(truth,cache/"truth.pt")
    torch.save(dict(opening=truth,last=truth),cache/"views.pt")
    torch.save(dict(pixels=target[:,None].expand(-1,8,-1,-1)),cache/"stream.pt")
    torch.save(dict(prediction=pages(frozen)),cache/"default.pt")
    for arm in C.data.ARMS:
        folder = tmp_path/"Run"/arm
        folder.mkdir(parents=True)
        t = {k:torch.from_numpy(x) for k,x in traces[arm].items()}
        torch.save(dict(t,threshold=.05), folder/"controller.pt")
        torch.save(pages(preds[arm]), folder/"live.pt")
    result = C.tables(tmp_path, cache)
    assert C.tables(tmp_path, cache) == result
    with np.load(tmp_path/"timeline.npz") as timeline, np.load(tmp_path/"previews.npz") as clips:
        assert np.array_equal(timeline["noise"],noise)
        assert timeline["hits"][:,105:107].tolist() == [[16,0],[16,16]]
        assert timeline["displayed_hits"][:,105:107].tolist() == [[0,0],[0,16]]
        assert timeline["streak"][:,105].tolist() == [0,1]
        assert clips["target"].shape == clips["displayed"].shape == (2,len(clips["index"]),64,64)
        assert set(np.arange(105,109)) <= set(clips["index"])
    torch.save(target,cache/"truth.pt")
    with pytest.raises(ValueError, match="pixel changes"):
        C.tables(tmp_path,cache)
