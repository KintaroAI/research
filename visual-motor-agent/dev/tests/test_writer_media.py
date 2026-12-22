"""Task 00306. Audit the disputed input and forced versus routed forecasts."""
import numpy as np
import pytest

import writer_media as M


def test_score_precedes_the_disputed_update():
    sums = np.stack([2*np.eye(3),2*np.eye(3)])
    for trained in (0,2):
        pair = sums.copy()
        pair[1,trained] += [.6,0,.8]
        np.testing.assert_allclose(M.match_scores(pair,0),[.6,0,.8])
    with pytest.raises(AssertionError):
        M.match_scores(sums,0)


@pytest.mark.parametrize("w,index,age,horizon",[("A",384,3,7),("D",384,3,7),("Discs",0,0,8)])
def test_key_replaces_the_suffix_readout(w,index,age,horizon):
    frames = np.arange(3*8).reshape(3,8,1,1)
    ids = np.zeros(M.ROWS[w],np.uint8)
    ids[index] = 2
    candidates,selected = M.forecast(w,ids,{(w,age):(frames,1)})
    assert selected==2
    assert candidates[selected,0,0]==16+horizon-1
    assert candidates[0,0,0]==horizon-1


def test_all_three_targets_are_required():
    minimum = {"joint":60,"D":80,"Discs":45}
    assert M.passes(minimum)
    for key in minimum:
        assert not M.passes({**minimum,key:minimum[key]-.01})


def test_playback_includes_both_sides_of_the_single_episode(monkeypatch):
    for f in ("opening","retention","curves","table"):
        monkeypatch.setattr(M,f,lambda data:None)
    monkeypatch.setattr(M,"snapshot",lambda data,t:t)
    frames = list(M.scenes(None))
    assert [t for t,n in frames if t is not None]==list(M.SAVES)
    assert sum(n for t,n in frames)<55*M.FPS
    assert M.PLAN[M.BEFORE//500]==("A",1920+27)
    assert M.AFTER-M.BEFORE==500
    assert min(dict(frames)[t] for t in M.COLLISION)>=2*M.FPS
