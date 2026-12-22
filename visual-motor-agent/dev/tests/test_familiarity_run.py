import numpy as np
import pytest
from familiarity_run import deploy,mark,select


def test_mark_ties():
    rows = np.array([[[.125,0],[.125,0]],[[.125,.01],[.19,.02]]],np.float32)
    assert mark("Relative",rows).tolist()==[True,False]
    assert mark("Absolute",rows).tolist()==[False,True]
    assert not mark("Visual",rows).any()
    with pytest.raises(ValueError):
        mark("Relative",-rows)


def test_mark_priority_and_majority_tie():
    s = np.array([[1.,0],[.8,.6],[0.,1.]])
    n,u = np.array([2,2,1]),np.array([1,2,0])
    assert select(s,n,u,s[0],False,0)==0
    assert select(s,n,u,s[0],True,0)==1
    assert select(s,n,n,s[0],False,2)==0
    assert deploy(s,n,u,s[[0,0,2]],np.array([True,False,True])).tolist()==[1,0,1]


def test_read_only_no_allocation():
    s = np.eye(3)
    n = np.array([1,0,0])
    assert select(s,n,n,s[0],False,0)==1
    assert select(s,n,n,s[1],True,0)==1
    assert deploy(s,n,n,s,np.repeat(False,3)).tolist()==[0,0,0]
