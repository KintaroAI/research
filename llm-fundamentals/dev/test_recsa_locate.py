"""Known lexical and aggregate cases for F441."""
import numpy as np
from recsa_locate import locator,verdict,contrast


def checks(n=15,lead=73,low=1,g=10):
    d = dict(Score=[g,low],Shift=[g,low],Mean=[5,1],Bag=[5,1])
    return verdict(n,lead,d,81)


if __name__=='__main__':
    assert checks()==dict(access='success',learned='success')
    assert checks(n=14)['access']=='negative'
    assert checks(lead=72)['access']=='negative'
    assert checks(g=9)['access']=='negative'
    assert checks(low=0)['access']=='inconclusive'
    assert contrast(np.ones(10),np.zeros(10))==[10]*3
    values = locator.overlap(np.array([[1,2],[2,3],[2,1]]),np.array([1,2]),np.ones(10001))
    np.testing.assert_allclose(values,[1,.5,1],atol=1.e-6)
    top = locator.choose(dict(Learned=values),np.array([0,3]))
    assert top['Learned'][0,:4].tolist()==[0,2,1,-1]
    assert top['Shift'][0,:4].tolist()==[1,0,2,-1]
    print('CPU decision, direction, bag and ranking cases pass.')
