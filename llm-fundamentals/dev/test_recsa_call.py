"""F525. A decision must not use the token being predicted."""
import numpy as np
from recsa_call_metrics import gates,hits
from recsa_trigger_scores import smoke
from recsa_caller import before


def tests():
    smoke()
    ids=np.arange(64)
    clean=before(ids,[40])
    ids[40:]=-1
    np.testing.assert_array_equal(clean,before(ids,[40]))
    assert clean[0].tolist()==list(range(8,40))
    values=np.array([0,.1,.9,1.])
    x=gates(values,values,.10,.9)
    assert list(x['Switch'])==[False,True,True,True]
    assert list(x['Mass'])==[False,False,True,True]
    assert list(x['Learned'])==[False,False,False,True]
    assert list(x['Displaced'])==[False,True,False,False]
    t=np.tile([1,2],(384,1))
    r=dict(x_log=np.tile([[[0,1,1,0],[1,0,0,1]]],(384,1,1)),
           x_first=np.stack([t[:,::-1],t],2))
    for gold in (True,False):
        a,b=hits(r,'x',t,np.full_like(t,gold))
        assert (a==gold).all() and (b==gold).all()


if __name__=='__main__':
    tests()
    print('Known and damaged reads, thresholds and suffix controls passed')
