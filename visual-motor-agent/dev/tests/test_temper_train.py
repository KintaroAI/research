from types import SimpleNamespace

import numpy as np

from temper_train import Temper,TwoRates,COLD,C,IDLE,Working
from temper_route import prefix,SAVES


def test_graph_is_specific_to_scalar_learning_rate():
    a = TwoRates.__new__(TwoRates)
    a.opt = SimpleNamespace(param_groups=[{"lr":C.LR}])
    a.capture,a.output = "warm","a"
    a.use_rate(COLD)
    assert a.capture is None and a.output is None
    a.capture,a.output = "cold","b"
    a.use_rate(C.LR)
    assert (a.capture,a.output)==("warm","a")
    a.use_rate(COLD)
    assert (a.capture,a.output)==("cold","b")


def test_change_after_reentry_only(monkeypatch):
    def switch(s,j):
        s.cold = s.active!=j and j==0 and not s.resident
        s.active = j
    monkeypatch.setattr(Working,"switch",switch)
    a = Temper.__new__(Temper)
    rates = []
    a.live = SimpleNamespace(use_rate=rates.append)
    a.resident,a.cold_rate,a.rate_log,a.active = [],False,[],3
    a.switch(3)
    a.switch(0)
    a.resident.append(0)
    a.switch(0)
    a.switch(IDLE)
    a.switch(0)
    assert a.rate_log==[False,True,True,False,False]
    assert rates==[COLD,C.LR,C.LR]


def test_crop_selected_axes():
    d = dict(ticks=np.array(SAVES),writes=np.arange(48000),parent=np.int64(1))
    s = prefix(d,6000)
    assert len(s["ticks"])==4 and s["writes"][-1]==5999 and s["parent"]==1
