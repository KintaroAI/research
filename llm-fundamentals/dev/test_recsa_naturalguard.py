"""F535. CPU arithmetic and decisions before opening the new outcomes."""
import numpy as np
import audit535 as audit
import recsa_natural_policy as metrics
from recsa_decoy_metrics import permission


def main():
    assert metrics.examples()==4
    rng = np.random.default_rng(3)
    shape = (512,128)
    x = rng.normal(size=shape)
    names = x< -1
    missing = x< -1.7
    on = rng.random(shape)<.12
    score = np.where(on,metrics.CUT+.5,metrics.CUT)
    near = rng.uniform(-1,1,shape)
    candidate = rng.uniform(-1,1,shape)
    candidate[::2,0] = near[::2,0]
    ok = permission(candidate.ravel(),near.ravel(),np.arange(x.size+1)).reshape(shape)
    flags = np.ones(shape,bool)
    logs = -rng.exponential(2,size=(*shape,2))
    y = rng.integers(4,size=shape)
    a = dict(log=logs,name=names,absent=missing,distant=names&~missing,active=flags,
             logit=score,allow=ok,tie=abs(candidate-near)<=1.e-5,reprice=candidate,best=near,
             remote=flags*128,near=flags*4,work=flags*64,target=y,first=rng.integers(4,size=logs.shape))
    out = metrics.score(a)
    assert out['costs']['Guard']['search']==on.sum()
    assert out['costs']['Guard']['accepted']==(on&ok).sum()
    audit.recount(a,out)
    a['log'] = np.stack([np.full(shape,-3.),np.where(ok,-2.,-4.)],2)
    out = metrics.score(a)
    assert out['decision']==out['assignment']=='success'
    audit.recount(a,out)
    print('CPU guard, enumeration, threshold, subgroup and full verdict tests passed')


if __name__=='__main__':
    assert __debug__
    main()
