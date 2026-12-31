"""F526. Check independence from other candidates and simple scoring controls."""
import torch
import numpy as np
from recsa_locator import Locator
from recsa_keyscore import Prior
from recsa_priorrank import checks,fixed,full


def test_key():
    torch.manual_seed(5221)
    net = Prior(Locator(torch.randn(10000,256)))
    x = torch.randint(10000,(8,48))
    assert torch.all(net(x)==0)
    with torch.no_grad():
        net.head[-1].weight.normal_()
    z = net(x)
    torch.testing.assert_close(z,net(x.flip(0)).flip(0))
    x[1:] = 5
    torch.testing.assert_close(z[0],net(x)[0])


def test_rank():
    lex = {k:np.zeros(10000,bool) for k in ('both','start','end')}
    lex['both'][2311] = True
    assert checks(lex)==7
    score = np.arange(16,dtype=float)/100
    v = np.r_[1.,np.zeros(15)]
    r = full(np.array([0,8,16]),score,v,score)
    np.testing.assert_array_equal(r,fixed(np.arange(16).reshape(2,8),score.reshape(2,8),v,score))
    np.testing.assert_array_equal(r[:,0,0],[7,0,0,4,7])


if __name__=='__main__':
    test_key()
    test_rank()
    print('F526 unit tests passed')
