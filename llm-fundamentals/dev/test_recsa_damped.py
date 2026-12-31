"""F577. Mixture and paired decision fixtures."""
import torch
import numpy as np
import recsa_damped_score as score
from test_recsa_headcache import fixtures


def cases():
    ok = [.005,.0001]
    low = [.0049,.0001]
    unclear = [.005,-.0003]
    miss = [-.0011,-.0012]
    assert set(score.decision(.8,.8,ok,ok,ok,ok,ok,ok).values())=={'success'}
    assert set(score.decision(.79,.81,ok,ok,low,ok,miss,ok).values())=={'negative'}
    assert score.decision(.81,.81,unclear,ok,ok,unclear,ok,ok)['retention']=='inconclusive'
    assert score.decision(.81,.81,ok,ok,ok,unclear,ok,ok)['selection']=='inconclusive'
    assert score.decision(.81,.81,ok,ok,ok,ok,ok,[-.001,-.002])['safety']=='inconclusive'
    p = torch.tensor([.25,.75],dtype=torch.float64)
    q = torch.tensor([.25*2**(-.05),1-.25*2**(-.05)],dtype=torch.float64)
    out = score.mix(p,q)
    assert abs(float(out.sum())-1)<1.e-15
    assert abs(float(-(out/p).log2().min())-score.LIMIT)<1.e-13
    return 6


if __name__=='__main__':
    print('F577',fixtures(),'cache tests,',cases(),'mixture and threshold cases passed')
