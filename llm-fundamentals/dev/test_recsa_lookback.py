"""F563. Timing, abstention, matched budgets and signed criteria."""
import numpy as np
from recsa_lookback_policy import policy,issue,decide,LIMITS
from audit558 import combine


def tests():
    rng=np.random.default_rng(563)
    y=rng.normal(size=(3,16))*5
    x=rng.normal(size=(3,16,4))*5
    a=policy(y,x)
    eq=np.testing.assert_array_equal
    for j in range(4):
        bad=x.copy()
        bad[:,:,j:]=100
        for k,new in policy(y,bad).items():
            eq(new[:,:,:j+1],a[k][:,:,:j+1])
    for name in ('History','Blind'):
        b=a['Rotated'+('Blind' if name=='Blind' else '')]
        eq(a[name].sum((0,1)),b.sum((0,1)))
    assert a['Blind'][:,:,0].all()
    f=policy(y*0+4,x*0)
    assert not f['History'].any() and f['Blind'].all()
    long,short,mem=rng.uniform(1,7,size=(3,16,128))
    never=np.zeros((16,4),bool)
    near=np.testing.assert_allclose
    near(issue(long,short,mem,never),long)
    near(issue(long,short,mem,~never),combine(long,combine(short,mem),.125,128))
    z=a['History'][0]
    hurt=mem.copy()
    hurt.reshape(-1,32)[~z.ravel()]=np.nan
    eq(issue(long,short,mem,z),issue(long,short,hurt,z))
    ok={k:[v,v,v] for k,v in LIMITS.items()}
    assert decide(ok)=='success'
    for k,v in LIMITS.items():
        assert decide(ok|{k:[v-.01]*3})=='negative'
        assert decide(ok|{k:[v,-1,v]})=='inconclusive'
    print('F563 skip and timing controls passed')


if __name__=='__main__':
    tests()
