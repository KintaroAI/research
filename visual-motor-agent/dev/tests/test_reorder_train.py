import numpy as np
import pytest
import reorder_train as R
import reorder_eval as E


@pytest.mark.parametrize("arm",R.ARMS)
def test_shared_training(monkeypatch,arm):
    stream = R.stream
    poked = []
    monkeypatch.setattr(stream,"check_inputs",lambda:poked.append(1))
    monkeypatch.setattr(stream,"recording",lambda tape:tape)
    monkeypatch.setattr(R.base,"fit",lambda *a,**kw:poked.append((a,kw)))
    R.train("out",arm,"vis","discs","tape")
    assert poked==[1,(("out",arm,"vis","discs","tape",stream.TAPE,stream.VISITS,R.SAVES),{"motion_seed":2})]


def test_assignment_boundary():
    errors = np.array([[.5,0.],[.375,0.],[.625,0.]])
    assert R.base.choose("Quarter",errors,None,0)==0
    assert R.base.choose("Three",errors,None,0)==1
    errors[1,0] = .25
    assert R.base.choose("Half",errors,None,0)==0
    assert R.base.choose("Quarter",errors,None,0)==1


def test_same_stream():
    assert R.base.schedule(R.stream.VISITS)==(R.stream.PLAN,R.SAVES)
    assert R.base.schedule(R.base.VISITS)==(R.base.PLAN,R.base.SAVES)
    assert len(R.SAVES)==46 and E.SAVES==R.SAVES
    assert R.stream.ENDS==(240000,336000,576000,696000,816000)
