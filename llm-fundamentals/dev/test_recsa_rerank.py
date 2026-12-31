"""F522. CPU fixtures for intervention, architecture and decision rules."""
import numpy as np
import torch
import recsa_locator as locator
import recsa_joint as joint
import recsa_jointdata as data
from recsa_rerank import checks


def test_positions():
    slot = np.arange(8)
    hard = 100+np.arange(56).reshape(8,7)
    keys = data.arrange(hard,slot)
    np.testing.assert_array_equal(keys.diagonal(),slot)
    np.testing.assert_array_equal(keys[keys>=100],hard.ravel())
    chosen = np.r_[0:96,128:224,256:448]
    np.testing.assert_array_equal(data.exchanges(chosen)[:48],np.arange(48,96))
    assert checks()==6


def test_initial():
    torch.manual_seed(5221)
    model = joint.Correction(locator.Locator(torch.randn(10000,256)))
    k = torch.randint(10000,(2,8,48))
    q = torch.randint(10000,(2,32))
    out = model(k,q)
    assert out.shape==(2,8) and (out==0).all()
    with torch.no_grad():
        model.head[-1].weight.normal_()
    z = model(k,q)
    torch.testing.assert_close(model(k.flip(1),q),z.flip(1))
    assert not torch.equal(z,model(k,q.flip(0)))


if __name__=='__main__':
    test_positions()
    test_initial()
    print('F522 CPU tests passed')
