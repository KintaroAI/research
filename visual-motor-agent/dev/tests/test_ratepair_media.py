from types import SimpleNamespace

import numpy as np
import pytest

import ratepair_media as M


def test_conditional_contrasts_keep_direction():
    assert M.contrasts([83,79,76])==(-4,3)


def test_matched_needs_one_rates_and_keep_residents():
    def row(rate,who):
        return SimpleNamespace(key=[0],writes=[0],cold=[who],evicted=[5],residents=[who],quarter=[rate])
    one,matched,keep = row(True,1),row(True,2),row(False,2)
    M.check_pair((one,matched,keep))
    with pytest.raises(AssertionError):
        M.check_pair((one,keep,keep))
    with pytest.raises(AssertionError):
        M.check_pair((one,one,keep))


def test_court_rate_excludes_both_outgoing_letters_and_skips():
    v = SimpleNamespace(start=1,end=6)
    r = SimpleNamespace(writes=np.array([0,2,5,0,0,5,0]),quarter=np.array([0,0,0,1,1,0,0],bool))
    assert M.visit_rate(r,v)=="¼ rate"
    r.quarter[3]=False
    assert M.visit_rate(r,v)=="Mixed"
    r.quarter[4]=False
    assert M.visit_rate(r,v)=="Full rate"
    r.writes[3:5]=5
    assert M.visit_rate(r,v)=="Idle"


def test_averages_count_each_visit_once_and_exclude_exact_384_from_midpoint():
    visits = M.S.timeline([4,4],[384,512])
    r = SimpleNamespace(rows={(t,""):{"paddle":{"hits":hits,"n":100}}
                              for t,hits in ((384,80),(768,74),(896,70))})
    d = SimpleNamespace(runs=[r],visits=visits)
    assert M.averages(d)==[75]
    assert M.averages(d,mid=True)==[74]


def test_misses_include_24k_and_use_unrounded_rates():
    row = {}
    for tick in M.S.TICKS:
        hits = 69999 if tick<=24000 else 70000
        row[tick,""] = {"paddle":{"hits":hits,"n":100000}}
    assert M.misses(SimpleNamespace(rows=row),"paddle","",24000)==1
