"""Control examples for F300."""
import unittest
import numpy as np
import unfold_role as role


def control():
    labels = np.broadcast_to(np.arange(4),(5,4))
    base = np.broadcast_to(np.eye(4),(4,9,5,4,4)).copy()
    def quality(x):
        return role.probe.credit(role.probe.margins(role.choose(x),labels,labels))
    assert (quality(base)==2).all()
    assert (quality(0*base)==1).all()
    assert (quality(base[:,:,:,:,[2,3,0,1]])==0).all()
    # A fixed background cancels forward and can bias reverse comparisons.
    base[1:] = np.arange(4)[None,None,None,:,None]*2
    x = quality(base)
    assert (x[:,:,0]==2).all() and (x[:,:,1]==0).any()


class TestUnfold(unittest.TestCase):
    def test_controls(self):
        control()

    def test_hidden_location(self):
        c = np.random.default_rng(1).integers(100,size=(4,9,7,4,4))
        picks = np.arange(7)%4
        np.testing.assert_array_equal(role.choose(c,picks),
                                      np.stack([c[t,:,j] for j,t in enumerate(picks)],axis=1))
        np.testing.assert_array_equal(role.choose(c),role.choose(c[[3,0,2,1]]))
        np.testing.assert_array_equal(role.choose(c),sum(c))

    def test_decision(self):
        blank = np.ones((9,1536,2,4),dtype='u1')
        x = {k:blank.copy() for k in role.NAMES}
        self.assertEqual(role.summarize(x)['decision'],'negative')
        x['Expanded'][0] = 2
        self.assertEqual(role.summarize(x)['decision'],'success')
        x['Expanded'][0,::4] = 1
        self.assertEqual(role.summarize(x)['decision'],'negative')


if __name__=='__main__':
    unittest.main()
