"""Task 00295. Keep the scheduler, episode boundaries and evidence independent."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

import assignment_check as check
import assignment_train as train


def test_rotation_and_substitution_conflicts():
    initial = train.data.grid("A",0)
    for i in range(16):
        other = train.data.substitute(np.roll(initial,7*i),i)
        assert train.board_key(initial)==train.board_key(other)
    train.check_schedule(train.PLAN)
    for bad in [(("A",0),), (("A",1922),("A",1922)), (("Discs",959),), (("Discs",1440),)]:
        with pytest.raises(ValueError):
            train.check_schedule(bad)


def test_four_contiguous_visits():
    assert len(train.PLAN)==1632 and len(train.SAVES)==41
    assert len(set(train.PLAN))==len(train.PLAN)
    for i,(first,last) in enumerate(zip(check.OPENINGS,check.ENDS)):
        w,k,n = train.VISITS[i]
        assert train.PLAN[first//500]==(w,k)
        assert train.PLAN[last//500-1]==(w,k+n-1)
        for tick in (0,500,3000,6000,12000,24000,48000,96000,last-first):
            assert first+tick in train.SAVES


def test_winners_and_random_reference():
    loss = np.array([[[1,0],[0,1]],[[0,3],[1,1]],[[1,0],[0,2]]],np.float32)
    rng = np.random.default_rng(295)
    assert [train.choose("Error",s,rng) for s in loss]==[0,1,0]
    assert [train.choose("Random",s,rng) for s in loss]==check.decisions("Random",loss).tolist()
    assert [train.choose("Single",s[:1],rng) for s in loss]==[0]*3
    loss[0,1,0] = np.nan
    with pytest.raises(ValueError):
        train.choose("Error",loss[0],rng)


def test_no_crossing_into_unseen_frames():
    class Codec:
        def codes(self,x):
            return x.float().reshape(1,-1,4,64,64)/255
        def paint(self,y):
            return y.flatten(1,2)
    class Net:
        def ahead_block(self,z):
            assert z.shape==(1,4,4,64,64)
            assert z.count_nonzero()==0
            return z[:,:2]
    trainers = [SimpleNamespace(bank=SimpleNamespace(slots=[Net()]))]
    history = torch.zeros((24,64,64),dtype=torch.uint8)
    history[16:] = 255
    assert train.evidence(Codec(),trainers,history).tolist()==[[1.,1.]]
    with pytest.raises(ValueError):
        train.evidence(Codec(),trainers,torch.cat((history,history[:1])))


def test_three_copy_competition():
    rng = np.random.default_rng(296)
    scores = np.array([[[1,0],[0,1],[0,1]],[[1,2],[1,3],[1,0]]]*25,np.float32)
    assert [train.choose("Three",s,rng) for s in scores]==[0,2]*25
    assert [train.choose("RandomThree",s,rng) for s in scores]==check.decisions("RandomThree",scores).tolist()
    assert train.copies("Three")==train.copies("RandomThree")==3
    with pytest.raises(ValueError):
        train.choose("Three",scores[0,:2],rng)


def test_margin_has_no_effect_on_first_episode_and_exact_threshold_holds():
    scores = np.array([[[2,2],[3,1],[1,1]],[[.5,1],[1,2],[.5,1.5]],
                       [[2,1],[.25,.25],[.5,1.5]],[[.46,0],[.25,.25],[0,.48]]],np.float32)
    for arm in train.MARGINS:
        history = []
        for x in scores:
            history.append(train.choose(arm,x,None,history[-1] if history else None))
        assert history[0]==2 and history[-1]==1
        assert history==check.decisions(arm,scores).tolist()
    assert train.choose("Quarter",scores[1],None,2)==2
    assert train.choose("Ten",scores[1],None,2)==0
    with pytest.raises(ValueError):
        train.choose("Half",scores[1],None,3)
