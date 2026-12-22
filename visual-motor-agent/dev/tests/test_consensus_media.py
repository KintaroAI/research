"""Task 00318. Keep actual adjacent readings and the primary readout distinct."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import consensus_media as M
from consensus_inputs import readings


def fixture(folder,break_votes=False):
    diff = np.array([715,836,936,959,986,1057,1111])
    chosen = np.zeros((2,len(M.PLAN)),np.uint8)
    chosen[:,672:1152] = 2
    chosen[0,diff] = 0
    loss = np.zeros((len(M.PLAN),7,2),np.float32)
    loss[diff,0] = [.07,.07]
    votes = loss.sum(-1)>.125
    if break_votes:
        votes[diff[0],0] = False
    np.savez(folder/"votes.npz",saves=readings(diff),different=diff,loss=loss,votes=votes,
             flags=np.stack((votes[:,0],votes.sum(1)>=4)),chosen=chosen,Single_chosen=chosen[0],
             Seven_chosen=chosen[1])
    (folder/"bounds.json").write_text(json.dumps({"thresholds":{"Maximum":.125}}))


def test_episodes_have_pre_update_and_post_update_readings(tmp_path):
    fixture(tmp_path)
    data = M.decisions(tmp_path,tmp_path)
    assert len(data.saves)==57 and len(data.pairs)==7
    assert [M.local(a) for a,b in data.pairs]==[44,165,265,288,315,386,440]
    assert data.pairs[0]==(357500,358000) and data.pairs[-1]==(555500,556000)
    assert all(data.saves.index(b)==data.saves.index(a)+1 for a,b in data.pairs)


def test_vote_pattern_checked_against_both_cost_components(tmp_path):
    fixture(tmp_path,break_votes=True)
    with pytest.raises(AssertionError):
        M.decisions(tmp_path,tmp_path)


def test_worst_values_include_all_later_readings_only_in_auto():
    data = SimpleNamespace(saves=(12000,24000,357500,358000,816000),scores={})
    for t in data.saves:
        data.scores["Single",t] = {"Auto":dict(joint=60,D=80,Discs=45),"Key":dict(joint=0,D=0,Discs=0)}
    data.scores["Single",12000]["Auto"]["joint"] = 0
    data.scores["Single",358000]["Auto"]["joint"] = 58
    data.scores["Single",816000]["Auto"]["D"] = 79
    row = M.assessment(data,"Single")
    assert row.lowest==dict(joint=58,D=79,Discs=45)
    assert row.count==4 and row.passed==2
    assert M.comparison(data,"Single",(357500,358000),"joint")=="60.00 → 58.00"


def test_all_readings_in_order_with_pairs_together(tmp_path,monkeypatch):
    fixture(tmp_path)
    data = M.decisions(tmp_path,tmp_path)
    for func in ("opening","curves","summary"):
        monkeypatch.setattr(M,func,lambda data:())
    monkeypatch.setattr(M,"snapshot",lambda data,t:(t,))
    monkeypatch.setattr(M,"event",lambda data,pair:pair)
    scenes = list(M.scenes(data))
    assert tuple(t for times,_ in scenes for t in times)==data.saves
    assert [s for s,n in scenes if len(s)==2]==data.pairs
    assert sum(n for s,n in scenes)<55*M.FPS
