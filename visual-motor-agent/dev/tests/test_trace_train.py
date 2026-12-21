from pathlib import Path

import pytest
import torch

import trace_train as T
import recall_train as R


def test_replay_matches_spacing_and_draws():
    old, times = R.schedule("G40")
    plan, ticks = T.schedule("Replay")
    assert ticks==times
    assert [w for w,_ in plan]==[w for w,_ in old]
    assert [i for w,i in plan if w=="A"]==list(range(1920,2400))
    assert [i for w,i in plan if w=="Discs"]==[357,735,844,326,173,536,771,723,280,455,541,236]
    assert all(("Discs",i) in T.data.schedule("Discs", False)[:1920] for w,i in plan if w=="Discs")


def test_continuations():
    T.check_grids()
    live, ticks=T.schedule("Live")
    assert live==T.data.schedule("Discs",False)[1920:2400]
    assert ticks==T.schedule("Slow")[1]
    main,ticks=T.schedule("Main")
    assert len(main)==1520 and main[0]==("A",2400) and main[-1]==("A",3919)
    assert ticks[-1]+240000==1000000
    for name,t in T.PROBES.items():
        assert t in ticks and int(name[4:])*1000==240000+t
        assert T.schedule(name)==R.schedule("Experienced")
    with pytest.raises(ValueError):
        T.schedule("Bad")


def test_partition():
    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.when = torch.nn.Parameter(torch.zeros(5))
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(3,4) for _ in range(6)])
            self.norm = torch.nn.LayerNorm(4)
            self.inp = torch.nn.Linear(1,3)
            self.out = torch.nn.Linear(4,1)
    net = Predictor()
    ids = T.group_ids(net)
    assert torch.bincount(ids.long()).tolist() == [0]+[16]*6+[11,13]
    assert torch.all(ids[:5]==7) and torch.all(ids[-5:]==8)
    for i in range(6):
        assert torch.all(ids[5+16*i:5+16*(i+1)]==i+1)
    net.unknown = torch.nn.Linear(1,1)
    with pytest.raises(ValueError):
        T.group_ids(net)


@pytest.mark.parametrize("arm",["Replay","Live","Main","Back500","Back750","Back1000"])
def test_loaded_state(monkeypatch,arm):
    from types import SimpleNamespace
    bank = SimpleNamespace(rows=torch.zeros(1,3,4),steps=torch.zeros(1))
    trainer = SimpleNamespace(bank=bank,slow=torch.zeros(4,dtype=torch.float64))
    def state(t):
        return dict(weights=torch.arange(4).float(),moments=torch.ones(2,4),updates=t//500*469)
    monkeypatch.setattr(T,'original',lambda _,t: (state(t), dict(tick=t)))
    monkeypatch.setattr(T.T,'checkpoint',lambda folder,t,mode: state(t+1200000))
    source=T.restore(arm,trainer,None,Path('.'))
    assert source['tick']==T.PROBES.get(arm,1200000 if arm=='Main' else 960000)
    assert torch.equal(bank.rows[0,0],torch.arange(4).float())
    assert bool(bank.rows[0,1:].any()) == (arm not in T.PROBES)
    assert bank.steps.item()==(0 if arm in T.PROBES else source['tick']//500*469)
    if arm=='Live':
        assert torch.equal(bank.rows[0,0].double(),trainer.slow)
