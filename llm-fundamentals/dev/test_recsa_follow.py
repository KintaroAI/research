"""F532. A synthetic link is useful only if followed from its actual source."""
import numpy as np
import recsa_links as m


def tests():
    x=np.full((40,48),m.MASK)
    x[0,:3]=71
    x[24,2]=71
    x[:33,5]=3
    x[30,0]=65
    x[[20,23],:4]=51
    links=m.index(x)
    assert links=={71:[0,24],51:[20,23]}
    def check(arm,center=0):
        return m.expand(arm,np.array([center]),x,np.array([51]),np.arange(100),links,
                        np.arange(40),[center],1)
    for arm,j in [('Event',24),('Broken',20),('Query',20),('Time',1),('Shift',19),('Random',1)]:
        assert check(arm)[0][0]==j
    assert check('Time',39)[0][0]==38
    np.testing.assert_array_equal(check('Event')[1],[2,0,0,1])
    np.testing.assert_array_equal(check('Random')[1],[0,1,2,0])
    y=np.arange(10)[::-1]
    ids=m.finalists(np.r_[y,y],np.zeros(20),np.arange(10))
    np.testing.assert_array_equal(ids,np.stack([np.arange(8),y[:8]]))
    assert m.decision([[12,1],[12,1]])=='success'
    assert m.decision([[12,0],[12,1]])=='inconclusive'
    assert m.decision([[11,1],[12,0]])=='negative'
    assert m.decision([[12,1],[12,-1]])=='inconclusive'
    rng=np.random.default_rng(5321)
    keys=rng.standard_normal((603,128)).astype('f')
    keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    trace=m.run(keys,keys[3],np.zeros(603),rng.integers(2000,size=(603,48)),
                np.arange(32),np.ones(2000),4)
    for letter,n in [('G',140),('S',140),('W',280)]:
        assert trace[letter+'_nodes'].shape==(n,3)
        assert len(np.unique(trace[letter+'_nodes'],axis=0))==n
    assert trace['Half_top'][1,0]==3
    print('Word links, substitution, boundaries, budget, tie breaks and decision checks passed.')


if __name__=='__main__':
    tests()
