import unittest
import numpy as np
import torch

import rolling_backup as rb


class Decisions(unittest.TestCase):
    def test_threshold(self):
        for arm in rb.POLICIES:
            self.assertEqual(rb.decide(arm,.03,.5),'release')
        self.assertEqual(rb.decide('incoming',.031),'keep')
        self.assertEqual(rb.decide('exam',.031,.03),'replace')
        self.assertEqual(rb.decide('exam',.031,.031),'keep')

    def test_switch(self):
        x = torch.arange(258).reshape(2,129) % 256
        y = rb.transform(x,'repeat')
        self.assertTrue((y[:,:33] == ord('z')).all())
        self.assertTrue(torch.equal(x[:,33:],y[:,33:]))
        self.assertTrue(torch.equal(x,rb.transform(rb.transform(x,'io'),'io')))

    def test_prior(self):
        rec = {}
        s = rb.Stream(rec,'trial',12,np.array([.4,.6]))
        for parent in (0,1):
            raw = np.ones((4,128,3))
            raw[:,:,parent] = 12
            raw[:,:,2] = .1
            s.add(raw,[parent]*4,parent,split=True)
            self.assertEqual(rb.select(s.pair[s.i-4:s.i]),parent)
            self.assertTrue((s.choice[s.i-4:s.i] == 2).all())
            s.next = rb.eb.merged(s.next,parent)
        s.add(np.ones((4,128,2)),[0]*4)
        np.testing.assert_allclose(s.prior.sum(2),1)
        np.testing.assert_allclose(s.online[-4:],1)
        self.assertTrue((s.bits[-4:,:,2] == 0).all())
