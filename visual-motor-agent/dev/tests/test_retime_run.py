import numpy as np
import retime_run as R


def test_mark_criterion():
    flags = np.zeros((29,2,336),bool)
    flags[:,:,112:224] = True
    flags[9,0,:10] = True
    flags[[1,9],1,0] = True
    assert R.recognize(flags)
    for case,pos in ((0,1),(10,0),(8,120),(2,260)):
        other = flags.copy()
        other[case,1,pos] ^= True
        assert not R.recognize(other)


def test_order_and_admission_are_distinct():
    cases = {k:np.eye(3) for k in R.WORLDS}
    flags = np.zeros(336,bool)
    flags[112:224] = True
    idx = np.array([0,1,2,112,113,224,225])
    stream = np.eye(3)[[0,2,0,1,1,2,2]]
    a,x = R.assign(stream,flags,idx,1,cases)
    b,y = R.assign(stream,flags,idx,2,cases)
    assert x["first_a"]==y["first_a"]==[0,1,0]
    assert x["abandoned"]==0 and y["abandoned"]==1
    assert a["chosen"].tolist()==[0,1,0,2,2,1,1]
    assert b["chosen"].tolist()==[0,1,0,1,1,2,2]
    assert np.flatnonzero(b["temporary"]).tolist()==[1,3,5]
