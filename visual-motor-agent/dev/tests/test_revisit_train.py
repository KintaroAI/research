from types import SimpleNamespace

import numpy as np
import pytest
import torch

import revisit_train as R


def test_all_shifts_previously_seen():
    assert len(set(R.OLD_A))==12
    seen = set(R.data.schedule("Discs",False)[:1920])
    assert all(("A",i) in seen for i in R.OLD_A)
    assert R.schedule("Practice")==R.schedule("Gentle")==R.schedule("Split")==R.B.schedule("Dual")


def test_replay_does_not_cross_windows():
    old = torch.arange(500)
    stream = []
    for episode in range(16):
        d = torch.arange(500)+1000+episode*500
        for piece in R.windows(d,episode,old):
            assert piece.shape==(1,32) and piece[0,-1]-piece[0,0]==31
            stream.append(piece[0,0].item())
        assert R.updates("Practice",(episode+1)*500)==len(stream)
    assert stream[::17]==list(range(469))
    assert [x for x in stream if x>=1000]==[1000+500*i+j for i in range(16) for j in range(469)]
    assert R.updates("Practice",96000)==95676
    with pytest.raises(ValueError):
        R.updates("Split",7)


def test_replay_continuation():
    previous,t = R.schedule("SmallReplay")
    assert (previous,t)==R.parent.schedule("Replay")
    visits,points = R.schedule("Visits")
    assert [i for w,i in visits if w=="A"]==list(range(2400,3920))
    ids = [i for w,i in previous+visits if w=="Discs"]
    assert len(ids)==len(set(ids))==50 and 0<=min(ids)<=max(ids)<960
    assert points==[0,*range(40000,779000,41000),779000]
    assert set(R.schedule("VisitSlow")[1]).issubset(points)
    assert R.updates("Visits",779000)==730702


@pytest.mark.parametrize("arm",R.ARMS[:-1])
def test_restore(arm,tmp_path,monkeypatch):
    bank = SimpleNamespace(rows=torch.zeros(1,3,4),steps=torch.zeros(1),
                           opt=SimpleNamespace(param_groups=[{"lr":0.}]))
    trainer = SimpleNamespace(bank=bank,slow=torch.zeros(4,dtype=torch.float64))
    w = torch.arange(4).float()
    old = w.double()+.000123
    state=dict(weights=w,moments=torch.ones(2,4),updates=1131228 if arm=="Visits" else 900480)
    monkeypatch.setattr(R.parent,"original",lambda _,t:(state,t))
    monkeypatch.setattr(R,"continued",lambda _:(state,old,246000))
    t=R.restore(arm,trainer,tmp_path,tmp_path)
    assert t==(246000 if arm=="Visits" else 960000)
    assert torch.equal(bank.rows[0,0],w) and torch.equal(bank.rows[0,1:],state["moments"])
    assert bank.steps.item()==state["updates"]
    assert bank.opt.param_groups[0]["lr"]==(7.5e-6 if arm in ("SmallReplay","HalfReplay","Gentle") else 3e-5)
    if arm in R.MEMORY:
        assert torch.equal(trainer.slow,old if arm=="Visits" else w.double())


def test_repeated_error_and_decay():
    gate = torch.tensor([1.,0.,.25],dtype=torch.float64)
    slow = torch.zeros(3,dtype=torch.float64)
    live = torch.ones(3)
    for n in range(32):
        R.adapt(live,slow,gate,torch.tensor([2.,3.]))
        assert gate[2].item()==pytest.approx(.25+3.75*(1-2**(-(n+1)/32)))
        assert torch.all((slow>0)&(slow<live)) and torch.all(live<1.)
    assert gate[1].item()==pytest.approx(.5)
    assert gate[0].item()==pytest.approx(5-4*2**(-32/4096))
    for _ in range(32):
        R.adapt(live,slow,gate,torch.zeros(2))
    assert gate[1].item()==pytest.approx(.25)
    assert gate[2].item()==pytest.approx(1.1875)


def test_familiar_loss_at_baseline():
    g=torch.tensor([1.,0.,.25],dtype=torch.float64)
    live=torch.ones(2)
    slow=torch.zeros(2,dtype=torch.float64)
    R.adapt(live,slow,g,torch.tensor([.25,.75]))
    np.testing.assert_allclose(g.numpy(),[1.,0.,.25])
    np.testing.assert_allclose(slow.numpy(),.25*(1-2**(-1/3000)))

def test_half_replay_matches_the_first_of_each_pair():
    from recovery_train import plan
    full = plan()
    episodes, saves = R.schedule("HalfReplay")
    assert saves == [0] + [40000*j + 500*(j-1) for j in range(1,26)]
    assert len(episodes) == 2024 and saves[-1] == 500*len(episodes)
    assert [n for kind,n in episodes if kind == "A"] == list(range(1920,3920))
    old = [episode for episode in full if episode[0] == "Discs"]
    assert len(old) == 50
    for i,tick in enumerate(saves[1:-1]):
        assert episodes[tick//500] == old[2*i]
    assert episodes[-1] == ("A",3919)
    assert R.updates("HalfReplay",saves[-1]) == 949256
    assert R.learning_rate("HalfReplay") == 7.5e-6
    assert "HalfReplay" not in R.MEMORY
