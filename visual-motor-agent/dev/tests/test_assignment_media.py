"""Tasks 00295–296. The same examples appear throughout, with fresh test choices."""
from types import SimpleNamespace

import numpy as np
import pytest

import assignment_media as M


def data(n=2):
    # Distinct grays encode each future frame and the copy that produced it.
    t = np.broadcast_to(np.arange(1,9,dtype=np.uint8)[:,None,None],(8,64,64))
    truth,clips = {},{}
    main,arms = ("Error",M.ARMS) if n==2 else ("Three",M.CAPACITY)
    for index,w in enumerate(M.WORLDS):
        for age in (0,3) if w!="Discs" else (0,):
            truth[w,age] = t[0]+9,t+90+age
            clips[w,age] = np.stack([t+base+age for base in (30,60,120)[:n]]),index%n
    score = {m:40 for m,_ in M.METRICS}
    return SimpleNamespace(truth=truth,clips=[clips]*len(M.SAVES),main=main,arms=arms,
                           chosen={arm:np.zeros(M.BOUNDS[-1],np.uint8) for arm in arms},
                           scores={name:[score]*len(M.SAVES) for name in (*arms,"Informed")})


@pytest.mark.parametrize("n",[2,3])
def test_scored_horizon_and_animated_trajectories(n):
    d = data(n)
    x,dx = (163,142) if n==2 else (135,123)
    for age,step in ((0,None),(3,None),(0,1),(0,8)):
        p = M.snapshot(d,1,age=age,step=step)
        for y,offset,selected in ((202,age,30),(312,age,60),(422,0,120 if n==3 else 30)):
            value = (step or (8 if y==422 else 7))+offset
            row = [p.image.getpixel((2*(x+dx*j),2*y)) for j in range(n+3)]
            copies = [base+value for base in (30,60,120)[:n]]
            assert row == [(v,)*3 for v in (10,*copies,selected+value,90+value)]


@pytest.mark.parametrize("n",[2,3])
def test_assignment_strip_hides_future_episodes_in_partial_group(n):
    d = data(n)
    old = M.snapshot(d,1).image.tobytes()
    assert M.SAVES[1] == 500
    d.chosen[d.main][1:] = n-1
    assert M.snapshot(d,1).image.tobytes() == old
    d.chosen[d.main][0] = n-1
    assert M.snapshot(d,1).image.tobytes() != old


def test_third_training_reports_first_episode_in_the_right_visit():
    for visit,(world,_,_) in enumerate(M.VISITS):
        a = np.zeros(M.BOUNDS[-1],np.uint8)
        a[M.BOUNDS[visit]:] = 2
        assert "no updates" in M.third_status(a[:M.BOUNDS[visit]])
        assert M.third_status(a).endswith(f"visit {visit+1} · {world} · episode 1")


@pytest.mark.parametrize("n",[2,3])
def test_samples_match_the_age_specific_decision(tmp_path,n):
    arrays = {}
    for w in M.WORLDS:
        loss = np.zeros((n,M.ROWS[w],2),np.float32)
        sample = np.zeros((n,len(M.SAMPLES[w]),8,64,64),np.uint8)
        if w!="Discs":
            loss[:-1,384,1] = 1
            sample[-1,1] = 45
        arrays[w+"_loss"] = loss
        arrays[w+"_sample"] = sample
        arrays[w+"_choice"] = M.choose(loss)
    path = tmp_path/"test_0.npz"
    np.savez(path,**arrays)
    clips = M.example(tmp_path,0,n)
    assert clips["A",0][1]==clips["Discs",0][1]==0
    frames,selected = clips["D",3]
    assert selected==n-1 and (frames[selected]==45).all()
    arrays["A_choice"][0] = 1
    np.savez(path,**arrays)
    with pytest.raises(AssertionError):
        M.example(tmp_path,0,n)


def test_video_covers_each_reading_and_replays_only_visit_ends(monkeypatch):
    monkeypatch.setattr(M,"snapshot",lambda d,i,age=0,step=None: (M.SAVES[i],age,step))
    monkeypatch.setattr(M,"curves",lambda p,d: None)
    monkeypatch.setattr(M,"table",lambda p,d: None)
    rows = [page for page,_ in M.scenes(None) if isinstance(page,tuple)]
    assert [t for t,age,step in rows if age==0 and step is None] == list(M.SAVES)
    assert [(t,s) for t,_,s in rows if s] == [(t,s) for t in M.ENDS for s in range(1,9)]
    assert rows[-1] == (M.SAVES[-1],3,None)
