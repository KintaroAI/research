import numpy as np
import pytest
import torch
from types import SimpleNamespace

import recall_train as R


def test_branches():
    ref = R.data.schedule("Discs",False)
    for arm in R.RESET:
        plan, ticks = R.schedule(arm)
        assert plan == ref[2400:] and ticks == [0,500,1000,2000,6000]
    rev, ticks = R.schedule("Reverse")
    assert rev[:12] == ref[2400:] and len(rev)==480 and rev[-1]==("Discs",1439)
    assert ticks[-1]==240000 and 48000 in ticks
    with pytest.raises(ValueError):
        R.schedule("G100")


@pytest.mark.parametrize("arm",R.SPACING)
def test_reminders(arm):
    seq, ticks = R.schedule(arm)
    ref = R.data.schedule("Discs",False)[1920:]
    for rule in ("A","Discs"):
        assert [x for x in seq if x[0]==rule]==[x for x in ref if x[0]==rule]
    gap = R.SPACING[arm]
    due = [i*500 for i in range(1,len(seq)) if seq[i-1][0]=="A" and seq[i][0]=="Discs"]
    assert len(due)==240000//gap and due[0]==gap and due[-1]==246000-gap//40
    assert [0,*due,246000]==ticks
    if arm=="G240":
        assert seq==ref


@pytest.mark.parametrize("arm",R.ARMS)
def test_weight_and_adam_restore(tmp_path,monkeypatch,arm):
    bank = SimpleNamespace(rows=torch.zeros(1,3,4),steps=torch.zeros(1))
    trainer = SimpleNamespace(bank=bank)
    d=tmp_path/"Run"
    d.mkdir()
    for t in (960000,1200000):
        (d/f"{t}.pt").write_bytes(b"test")
    h=R.hashlib.sha256(b"test").hexdigest()
    monkeypatch.setattr(R,"SOURCES",{k:h for k in R.SOURCES})
    def load(folder,tick,mode):
        return dict(weights=torch.arange(4),moments=torch.ones(2,4),updates=tick//500*469)
    monkeypatch.setattr(R.T,"checkpoint",load)
    source=R.restore(arm,trainer,tmp_path,tmp_path)
    if arm=="Fresh":
        assert source is None and not bank.rows.count_nonzero()
    else:
        assert source["experiment"]==(240 if arm=="Letters" else 241)
        assert source["tick"]==(1200000 if arm in R.RESET else 960000)
        np.testing.assert_array_equal(bank.rows[0,0],np.arange(4))
    assert bank.steps.item()==(0 if arm in R.RESET else 900480)
    assert (bank.rows[0,1:]==(0 if arm in R.RESET else 1)).all()
