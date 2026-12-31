"""F538. Separate content association from simply knowing a predecessor."""
import numpy as np
import recsa_chain_index as m


def price(width):
    k=1
    total=0
    for stop in width:
        total+=2*k
        k=min(2*k,stop)
    return total+3*k


def tests():
    assert price(m.WIDTH)==1342 and price(m.WIDE)==2684
    q=m.unit(np.array([[1.,0.]]))
    # A first glimpse alone favors memory 0. A useful second cue favors 1.
    keys=m.unit(np.array([[1.,0.],[1.,.4]]))
    u=m.revise(q,np.array([[0,1]]),'Chain')
    bad=m.revise(q,np.array([[0,-1]]),'Chain')
    assert (q@keys.T).argmax()==0 and (u@keys.T).argmax()==1 and (bad@keys.T).argmax()==0
    rng=np.random.default_rng(5380)
    z=rng.normal(size=(128,12))
    ids=rng.permutation(len(z))
    a=q.repeat(4,0)
    np.testing.assert_array_equal(m.revise(a,z[:4,:2],'Chain'),
        m.revise(a,z[ids,:2][np.argsort(ids)[:4]],'Chain'))
    keys=np.arange(12)[None,::-1].repeat(2,0)
    vals=np.zeros_like(keys,dtype='d')
    np.testing.assert_array_equal(m.rank(np.hstack([keys,keys]),np.hstack([vals,vals])),
                                  np.tile(np.arange(8),(2,1)))
    assert m.judge({'a':[60,1],'b':[70,2]})=='success'
    assert m.judge({'a':[59,1],'b':[70,2]})=='negative'
    assert m.judge({'a':[60,1],'b':[70,0]})=='inconclusive'
    assert m.judge({'a':[60,-1],'b':[59,1]})=='negative'
    print('Planted association, damage, identity, ties and both work budgets checked.')


if __name__=='__main__':
    tests()
