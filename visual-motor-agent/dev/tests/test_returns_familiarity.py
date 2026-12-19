"""Check isolation and the no-displacement comparison for task 00212."""
import copy
import numpy as np
import torch

import returns_familiarity as F


def small():
    return F.C.L.Model(dict(F.C.MODEL, code=4, depth=2, d_model=16, layers=2, heads=2))


def test_matched_windows_and_split():
    frames = np.arange(128000, dtype=np.int64)[:, None, None]
    first = []
    for j in range(4):
        past, p, q = F.batches(frames, j, "seen")
        future, u, v = F.batches(frames, j, "unseen")
        first.extend((past,future))
        assert p.shape == u.shape == (64, 8, 32, 1, 1)
        assert q.shape == v.shape == (16, 32, 1, 1)
        assert torch.equal(p-past, u-future) and torch.equal(q-past, v-future)
        assert p.max() < q.min() <= q.max() < 120000 <= u.min() <= u.max() < v.min()
        assert torch.unique(p[:,:,0]).numel() == 512
        assert ((p[:,:,1:]-p[:,:,:-1]) == 1).all()
    assert sorted(first) == list(range(112000,128000,2000))


def test_idle_path_rounding_and_direction():
    w = torch.tensor([.1, .27, -.5])
    s = torch.tensor([.2, .1, -.8], dtype=torch.float64)
    idle = list(F.idle_path(w,s))
    assert [i for i,_,_ in idle] == [0,1,8,32,64]
    a = F.C.Averages(torch.nn.Linear(2,1),False,halves=(3000,),feedback=(3000,7000))
    a.live.copy_(w)
    a.values["H3000"].copy_(s)
    for i in range(65):
        if i:
            a.advance()
        for t, W, S in idle:
            if i==t:
                assert torch.equal(W,a.live)
                assert torch.equal(S,a.values["H3000"])
                torch.testing.assert_close(W.double()-S, (w.double()-s)*2**(-i/2100), rtol=0,atol=2e-6)


def test_probe_restores_moments_and_does_not_mutate_source(monkeypatch):
    torch.manual_seed(2)
    monkeypatch.setattr(F,"STEPS",(0,1,3))
    m = small()
    tr = F.C.Trainer(m,"Feedback",False,halves=(3000,),feedback=(3000,7000))
    train = torch.randint(256,(3,8,32,64,64),dtype=torch.uint8)
    tr.step(train[2])
    saved = dict(state=m.state_dict(), averages=tr.average.values, updates=1,
                 optimizers=[o.state_dict() for o in tr.opts])
    for opt in saved['optimizers']:
        opt['param_groups'][0].update(capturable=True, fused=True)
    original = copy.deepcopy(saved)
    idle = {t:(w,s) for t,w,s in F.idle_path(tr.average.live,tr.average.values[F.KEY],F.STEPS)}
    endpoint, reader = small(), small()
    out = F.probe(endpoint,reader,saved,train,train[0],idle)
    assert out[0]['fast_extra']==out[0]['slow_move']==out[0]['slow_extra']==0
    assert all(out[1][k]>0 for k in out[1] if k!='step')
    assert out==F.probe(endpoint,reader,saved,train,train[0],idle)
    torch.testing.assert_close(saved, original, atol=0, rtol=0)
    for opt in tr.opts:
        opt.param_groups[0].update(capturable=False, fused=False, foreach=False)
    for batch in train:
        tr.step(batch)
    torch.testing.assert_close(m.state_dict(), endpoint.state_dict(), atol=0,rtol=0)
    assert out[-1]['live_rmse'] == F.rmse(m, train[0])


def test_clip_repetition_needs_all_32_frames():
    frames = np.arange(64,dtype=np.uint8)[:,None,None]
    frames = np.concatenate([frames,frames[:32],frames[32:]])
    frames[-1] = 0
    count = F.repeats(frames,boundary=64)
    assert count(np.array([0,32,64,96])) == 3
    assert count(np.array([96])) == 0
