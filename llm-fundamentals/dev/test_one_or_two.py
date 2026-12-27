import unittest
import numpy as np
import torch
import one_or_two as ot


class Single(unittest.TestCase):
    def test_absolute_gate(self):
        def row(cost,probe):
            return dict(scores=dict(total=cost,S=cost,G=cost,updates=2048),after={'old-G':dict(routed=probe)})
        self.assertTrue(ot.paired(row(2,2),row(1.95,2.02))['passed'])
        self.assertFalse(ot.paired(row(2,2),row(1.95,2.031))['passed'])
        self.assertFalse(ot.paired(row(2,2),row(1.98,1.9))['passed'])

    def test_prior_to_update(self):
        torch.set_num_threads(2)
        net=ot.te.Model(200,0)
        opt=ot.slow.slow_optimizer(net)
        seq=torch.arange(129).view(1,-1)
        before=ot.sv.predict(net,seq)
        raw,i=ot.st.fit([net],[opt],[4096],seq,0)
        self.assertEqual(i,0)
        np.testing.assert_array_equal(before.numpy(),raw[:,0].numpy())
        self.assertAlmostEqual(opt.param_groups[0]['lr'],.0001)
