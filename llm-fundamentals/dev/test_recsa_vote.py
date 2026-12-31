"""F560. Timed votes, ties, schedule invariance and sharp limits."""
import numpy as np
from recsa_vote_policy import ARMS,limits,vote,decide,issue
from audit560 import scalar
eq=np.testing.assert_array_equal


def tests():
    rng=np.random.default_rng(560)
    x=rng.integers(24,15720,size=(16,4,8))
    x[0]=500*np.arange(32).reshape(4,8)
    x[8]=x[0]  # Keep the rotated history disjoint at the tie fixture too.
    x[1]=x[0]
    x[1,1,5]=x[1,0,2]+40
    x[2]=x[0]
    x[2,1,2]=x[2,1,0]+96
    assert vote(x,'Trail')[0][1,1]==x[1,1,5]
    assert vote(x,'Carry')[0][1,1]==x[1,1,0]
    assert vote(x,'Cluster')[0][2,1]==x[2,1,0]
    for a in ARMS:
        y,n=vote(x,a)
        rebuilt,m=scalar(x,a)
        eq(y,rebuilt)
        assert n==m
        eq(y[0],x[0,:,0])
        for j in range(3):
            z=x.copy()
            z[:,j+1:]=55
            eq(y[:,:j+1],vote(z,a)[0][:,:j+1])
    assert vote(x,'Trail')[1]==vote(x,'Wrong')[1]==1920
    assert vote(x,'Cluster')[1]==256
    for b in (False,True):
        clean={k:[v]*3 for k,v in limits(b).items()}
        assert decide(clean,b)=='success'
        for k,v in limits(b).items():
            assert decide(clean|{k:[v-.0001]*3},b)=='negative'
            assert decide(clean|{k:[v,-.1,v]},b)=='inconclusive'
    y=rng.uniform(1,10,(3,8,128))
    assert ((issue(*y)-y[0]).sum(1)<=-np.log2(.875)+1e-10).all()
    print('F560 vote timing, work, ties, mixture and decisions passed')


if __name__=='__main__':
    tests()
