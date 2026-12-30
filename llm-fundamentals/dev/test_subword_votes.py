"""F349. Synthetic backoff, ties, causal retrieval and negative decisions."""
import unittest
import numpy as np
import vote_lookup as lookup
import vote_probe as probe


def suffix():
    x=np.zeros((8,16),dtype='<u2')
    x[:,-2:]=[[3,1],[5,3],[4,1],[2,1],[300,7],[1,256],[3,1],[0,0]]
    query=x[[0,3,4,5,7]].copy()
    query[1,-2]=9
    query[2,-3]=1
    query[4,-1]=4
    out=lookup.literal(query,x)
    for i,(length,a,b) in enumerate(out['Literal']):
        picked=np.sort(out['order'][a:b])
        assert length==[16,1,2,16,0][i]
        np.testing.assert_array_equal(picked,[[0,6],[0,2,3,6],[4],[5],list(range(8))][i])


def ties():
    matrix=np.eye(12)
    bank=np.repeat(matrix,12,axis=0)[::-1]
    selected=lookup.exact(matrix,bank)
    np.testing.assert_array_equal(selected,np.arange(144).reshape(12,12)[::-1,:10])
    ids=np.tile(np.arange(10),(2,1))
    table=dict(order=np.arange(12),Literal=np.array([[1,0,3],[0,0,12]]),
               Float=ids,Packed=ids,Beam=ids)
    y=lookup.votes(table,np.arange(12),np.array([0,11]))
    np.testing.assert_allclose(y['votes_Float'][:,0],[.1,0])
    np.testing.assert_allclose(y['votes_Literal'][:,0],[1/3,1/12])


def causal():
    x=np.arange(192)[None,:]
    obs=lookup.observed(x)
    for j,i in enumerate((160,168,176,184)):
        alt=x.copy()
        alt[:,i:]=1000
        np.testing.assert_array_equal(obs[j],np.arange(i-16,i))
        np.testing.assert_array_equal(lookup.observed(alt)[j],obs[j])


def interpolation():
    reader=np.array([2.,1.])
    p=np.array([1.,.5])
    for w,expected in [(0.,reader),(.5,[-np.log2(.625),1.]),(1.,[0.,1.])]:
        np.testing.assert_allclose(probe.cost(reader,p,w),expected)
    data={'votes_'+k:np.zeros((2,2)) for k in lookup.METHODS}
    data['votes_Beam'][:]=1
    choice=probe.pilot(reader,data)['weights']
    assert set(choice.values())=={0.}
    data['votes_Packed'][:]=1
    choice=probe.pilot(reader,data)['weights']
    assert choice['Packed']==choice['Beam']==.2


def decision():
    def row(gain,lo,weight=.01):
        stat=dict(estimate=gain,ci95=[lo,.1])
        arm=dict(weight=weight,gain=stat,over_permuted=stat)
        return probe.judge(dict(arms=dict(Packed=arm),compare=dict(retained=stat)))
    assert row(.005,.001)==('success','success')
    assert row(.005,-.001)[0]=='inconclusive'
    assert row(.004,.001)[0]=='negative' and row(.01,.001,0.)[0]=='negative'


class Votes(unittest.TestCase):
    def test_suffix(self):
        suffix()

    def test_neighbors(self):
        ties()

    def test_history(self):
        causal()

    def test_formula(self):
        interpolation()

    def test_screen(self):
        decision()


if __name__=='__main__':
    unittest.main()
