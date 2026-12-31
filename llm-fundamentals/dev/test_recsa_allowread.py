"""F517. Tie, empty, extreme and identity checks."""
import numpy as np
from recsa_allowread import permissions,mix,keep,decision


def checks():
    local=np.array([.25,.4,.3,.7])
    edges=np.array([0,1,1,3,4])
    remote=np.array([.25,-.9,.5,.2])
    p,h=permissions(local,edges,remote,np.arange(4))
    assert p[0]==.5 and p[1]==1 and p[2]>.5>p[3]
    np.testing.assert_array_equal(h,[False,True,True,False])
    a=np.full((4,2,2),-1.)
    b=np.full_like(a,-4.)
    np.testing.assert_allclose(np.exp2(mix(a,b,p))[:,0,0],.5*(1-p)+.0625*p)
    assert keep(281,80) and not keep(280,80) and not keep(281,79)
    assert decision([10,0],10)=='inconclusive' and decision([10,1],10)=='success'
    assert decision([10,1],10,False)=='negative' and decision([9,1],10)=='negative'


if __name__=='__main__':
    checks()
    print('Permission and safety checks passed')
