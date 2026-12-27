import numpy as np
import pytest

from slow_vision import compare, stop
from slow_vision_score import names, verdict


def test_early_thresholds_require_same_world_and_all_four():
    base = dict(A=[3300]*4, Discs=[300]*4)
    # 614/2048 < 30%. 615/2048 clears 30%. All blocks must also clear 20%.
    assert not any(stop(base,dict(A=base["A"],Discs=[146,146,147,147])).values())
    assert stop(base,dict(A=base["A"],Discs=[146,146,146,147])) == dict(A=False,Discs=True)
    assert not any(stop(base,dict(A=[2500]*4,Discs=[30,30,30,198])).values())
    assert stop(base,dict(A=[2100]*4,Discs=[30,30,30,198])) == dict(A=True,Discs=False)


def test_stopped_has_no_final_row():
    config = dict(decisions=dict(Tenth=dict(stop=dict(A=False,Discs=True)),
                                 Hundredth=dict(stop=dict(A=False,Discs=False))))
    assert set(names(config)) == {"Original","Both500","Both3000","Tenth500","Hundredth500","Hundredth3000"}


def sample(a=100,d=100,edge=100,obj=100,clips=0):
    def score(n):
        return dict(forecast=dict(n=100,hits=n))
    return dict(A=score(a),Discs=score(d),
                cursor=dict(clips=1224,exact_clips=clips,edge_mae=edge,object_mae=obj))


def test_all_conditions_and_boundaries():
    standard = sample(70,70,20,20,1224)
    def judge(**kwargs):
        return verdict(sample(),standard,sample(**dict(dict(a=91,d=91,edge=40,obj=40,clips=1163),**kwargs)))
    assert judge()["passed"]
    for key,value in (("a",90),("d",90),("edge",40.001),("obj",40.001),("clips",1162)):
        assert not judge(**{key:value})["passed"]
    with pytest.raises(ValueError):
        verdict(sample(),sample(),standard)


def test_archive_parity_is_exact(tmp_path):
    path = tmp_path/"case.npz"
    expected = np.array([0,255],np.uint8)
    np.savez(path,a=expected)
    compare(path,{"a":expected})
    with pytest.raises(AssertionError):
        compare(path,{"a":expected+1})
    with pytest.raises(AssertionError):
        compare(path,{"a":expected.astype(np.int32)})
    with pytest.raises(ValueError):
        compare(path,{})
