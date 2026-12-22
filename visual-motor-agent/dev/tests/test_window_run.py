import numpy as np
from window_run import assign,read,verdict


def test_write_and_read_are_separate():
    keys = np.array([[1,0],[1,0],[0,1]],float)
    ids,sums = assign(keys,[False,True,True],{2,3})
    assert ids.tolist()==[0,1,2]
    assert read(sums,keys).tolist()==[[0,0,0],[0,0,2]]


def test_advance():
    r = [[[dict(correct=1632,passed=k==2) for k in range(3)] for _ in range(6)] for _ in range(3)]
    assert verdict(r)["advance"]
    r[2][3][2]["correct"]=1629
    assert not verdict(r)["advance"]
