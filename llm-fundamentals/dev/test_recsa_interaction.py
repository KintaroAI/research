"""F545. Synthetic matching and predeclared acceptance criteria."""
from collections import Counter
import numpy as np
import torch
from recsa_interaction_data import interactions
from recsa_interaction_model import verdict


def counts(q,x,prior,mask):
    answers=[]
    for n in (1,2):
        queries=Counter(tuple(q[i:i+n]) for i in range(len(q)-n+1))
        bank=Counter(tuple(x[i:i+n]) for i in range(len(x)-n+1))
        a=np.zeros(8)
        for k in queries.keys() & bank.keys():
            if not any(mask[i] for i in k):
                continue
            m=queries[k]
            r=sum(float(prior[i]) for i in k)/n
            a+=[m,m*r,m*r*r,0.,m*r*(bank[k]>1),m*r*(m>1),1.,r*r]
            a[3]=max(a[3],r)
        answers.extend(a)
    return answers


def tests():
    rng=np.random.default_rng(624)
    q=rng.integers(0,24,(64,96))
    x=rng.integers(0,24,(64,128))
    x[0]=20
    q[0]=3
    x[1]=q[1,0]=6
    prior=rng.uniform(.25,8,24).astype('f')
    mask=rng.random(24)>.25
    ref=[counts(u,v,prior,mask) for u,v in zip(q,x)]
    actual=interactions(*map(torch.as_tensor,[q,x,prior,mask])).numpy()
    np.testing.assert_allclose(actual,ref,rtol=1e-6,atol=1e-5)
    for need in (90,45,30):
        assert verdict([[need,1]],[need])=='success'
        assert verdict([[need,0]],[need])=='inconclusive'
        assert verdict([[need-1,1]],[need])=='negative'


if __name__=='__main__':
    tests()
    print('F545 exact counts, repeated and rare terms, decisions passed.')
