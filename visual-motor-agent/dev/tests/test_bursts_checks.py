"""Task 00288. Audit fixtures and deliberate errors in both feedback schedules."""
import numpy as np
import pytest
import torch

import bursts_audit as A
import bursts_checks as C
import bursts_live as B
from tests.test_bursts_live import synthetic


def test_two_seeded_schedules_and_separation():
    mask = B.data.noise()
    visits = B.D.schedule()
    placed = C.check_intervals(mask,visits)
    assert len(placed) == 130 and sum(b-a for a,b in placed) == 325
    a,b = placed[0]
    mask[b+1:b+3] = True
    with pytest.raises(ValueError,match="eight clean"):
        C.check_intervals(mask,visits)
    mask = B.data.test_noise()
    A.check_noise(mask)
    mask[np.flatnonzero(mask)[-1]] = False
    with pytest.raises(ValueError,match="Open burst"):
        A.check_noise(mask)


def test_recount_variable_durations_and_reject_misreported_latency():
    visits, noise = B.D.schedule(), B.data.noise()
    placed = C.check_intervals(noise,visits)
    kinds = np.concatenate([np.repeat(v["kind"],v["stop"]-v["start"]) for v in visits])
    durations = np.resize([32,32,36,36,44,44,52,52],len(noise))
    traces,y,shown,preds = synthetic(visits,noise)
    summary = B.summarize(visits,traces,y,shown,preds,noise,durations)
    def audit(arm):
        ctl = {k:torch.from_numpy(x) for k,x in traces[arm].items()}
        C.verify_live(arm,summary,visits,kinds,durations,placed,noise,ctl,y,shown,preds[arm])
    for arm in A.ARMS:
        audit(arm)
    C.decision(summary)
    summary["arms"]["One"]["late"]["bursts"]["3"]["frames"][0] += 4
    with pytest.raises(ValueError,match="recovery timing"):
        audit("One")
    summary["arms"]["Four"]["late"]["changes"]["frames"][0] -= 4
    with pytest.raises(ValueError,match="timing mismatch"):
        audit("Four")
    summary["decision"]["preferred"] = "One"
    with pytest.raises(ValueError,match="ranking"):
        C.decision(summary)


def test_feedback_frames_exclude_first_correct_window():
    frames = np.array([32,32,36,52])
    assert C.latency(np.array([True,True,True,False]),frames) == (3,100)
    assert C.latency(np.zeros(4,bool),frames) == (0,0)
    assert C.latency(np.ones(4,bool),frames) == (None,None)
