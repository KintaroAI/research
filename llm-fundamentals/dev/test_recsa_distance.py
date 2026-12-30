"""F431. Check boundaries and counterfactuals on CPU."""
import numpy as np
from recsa_distance import decision,prompt,describe


def checks():
    def d(lead,gap,point,lo,hi,l):
        return decision(dict(Dense=100),dict(Dense=lead),dict(Dense=gap),(l,),(point,lo,hi))
    assert d(80,50,.1,.01,.2,-.05)==dict(Dense='success',advantage='Learned')
    assert d(79,50,.1,.01,.2,-.051)==dict(Dense='negative',advantage='neither')
    assert d(80,49,.1,0,.2,0)==dict(Dense='negative',advantage='neither')
    assert d(80,60,-.1,-.2,-.01,.05)['advantage']=='Dense'
    assert d(80,60,-.1,-.2,0,.05)['advantage']=='neither'
    assert len(set(prompt.pick()))==128
    x = np.array([0,1,0,1,0,0,0,0,0])
    assert prompt.placement(x,0,8,['20','2e'])==(4,True)
    assert prompt.placement(x,4,8,['20','2e'])==(7,False)
    a = dict(scores=np.array([[[1,1],[1,2]],[[0,1],[1,0]],[[1,0],[0,1]]]))
    assert describe(a,np.ones(3))['wins']==1


if __name__=='__main__':
    checks()
    print('F431 threshold, tie and insertion checks pass.')
