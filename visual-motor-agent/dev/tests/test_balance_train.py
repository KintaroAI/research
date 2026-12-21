from types import SimpleNamespace
import pytest
import torch

import balance_train as B


def test_schedules():
    assert B.schedule("Quarter") == B.parent.schedule("Live")
    episodes, times = B.schedule("QuarterLong")
    assert episodes == [("A", i) for i in range(1920, 3920)]
    assert times == [40000*j for j in range(26)]
    assert episodes[:480] == B.schedule("Quarter")[0]
    assert episodes[480:] == B.schedule("Long")[0]
    assert "QuarterLong" not in B.MEMORY
    assert B.schedule("DualReplay") == B.parent.schedule("Replay")
    assert B.schedule("Long") == B.parent.schedule("Main")
    assert B.schedule("LongSlow") == ([],B.schedule("Long")[1])
    assert B.schedule("Long")[1][-1]+240000 == 1000000
    for arm in B.NEW:
        plan, saves = B.schedule(arm)
        assert plan == [("D",i) for i in range(192)]
        assert saves == [0,500,3000,12000,24000,48000,72000,96000]
        assert not set(plan).intersection(B.data.schedule("Discs",False))
    with pytest.raises(ValueError):
        B.schedule("Live")


@pytest.mark.parametrize("arm",B.ARMS[:-1])
def test_state_and_rate(monkeypatch,tmp_path,arm):
    bank = SimpleNamespace(rows=torch.zeros(1,3,5),steps=torch.zeros(1),
                           opt=SimpleNamespace(param_groups=[dict(lr=0.)]))
    trainer = SimpleNamespace(bank=bank,slow=torch.zeros(5,dtype=torch.float64))
    weights = torch.arange(5).float()
    moments = torch.arange(10).float().reshape(2,5)
    state = dict(weights=weights,moments=moments,updates=1125600 if arm=="Long" else 900480)
    inherited = weights.double()+0.005
    monkeypatch.setattr(B.parent,"original",lambda _,t:(state,dict(tick=t)))
    monkeypatch.setattr(B,"continued",lambda _:(state,inherited,dict(tick=240000)))
    info = B.restore(arm,trainer,tmp_path,tmp_path)
    assert info["tick"] == (240000 if arm=="Long" else 960000)
    assert torch.equal(weights,bank.rows[0,0]) and torch.equal(moments,bank.rows[0,1:])
    assert bank.steps.item() == state["updates"]
    assert bank.opt.param_groups[0]["lr"] == (7.5e-6 if arm in ("Reduced","Quarter","QuarterLong") else 3.e-5)
    if arm in ("Dual","Long","DualReplay"):
        assert torch.equal(trainer.slow,inherited if arm=="Long" else weights.double())
    else:
        assert not trainer.slow.any()


def test_wrong_archive(tmp_path):
    (tmp_path/"240000.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="source"):
        B.continued(tmp_path)
