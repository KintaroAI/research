"""CPU tests of F248 decisions, graph input indexing, memory and timing."""
from unittest.mock import patch
import unittest

import numpy as np
import torch

import audit248
import path_deploy as study


class Deploy(unittest.TestCase):
    def test_thresholds(self):
        self.assertTrue(all(study.boundaries()+study.combined.synthetic()))

    def test_indices(self):
        self.assertEqual(study.offsets(dict(target=1200,pair=['Tom','Bob'])),
                         ([0,0,0,1,1,1],[1199,1200,1201]*2))
        with self.assertRaises(AssertionError):
            study.offsets(dict(target=1200,pair=['Tom','Lily']))

    def test_overwritten_output(self):
        # A graph reuses a mutable output buffer. Each variant must retain its own labels.
        output = torch.empty(2,1100,2)
        def graph(x):
            output[:,:,0] = (1-x[:,0,None])*4
            output[:,:,1] = x[:,0,None]*4
            return output
        row = dict(target=1000,pair=['AAA','BBB'])
        ids = torch.zeros(1,2,2,1100,dtype=torch.int64)
        ids[:,1,:,0] = 1
        ids[:,:,1,1000:1003] = 1
        with patch.object(torch.Tensor,'cuda',lambda self:self):
            y,_,_ = study.names(None,graph,'Recent',([row],ids),False,False)
        self.assertGreater(y[0,0,0],y[0,0,1])
        self.assertGreater(y[0,1,1],y[0,1,0])
        np.testing.assert_allclose(y[0,0],y[0,1,::-1])

    def test_order_balance(self):
        times = {'Dense':1.5,'Key4':1.2,'Recent':1.}
        trials = [[[dict(arm=a,seconds=times[a]*(1+i)) for a in order]
                  for order in study.bf.audit.ORDERS] for i in range(3)]
        summary = study.summarize(trials)
        audit248.verify_clock(dict(trials=trials,summary=summary))
        self.assertAlmostEqual(summary['Key4']['speedup'],1.25)
        trials[0].reverse()
        with self.assertRaises(AssertionError):
            study.summarize(trials)

    def test_memory(self):
        row = dict(before=0,model=2048,inputs=(32*8192+1)*8,resident=3000000,
                   buffer=131072,pool=16<<20,peak=4900000)
        row['footprint'] = study.footprint(row['resident'],row['buffer'],row['pool'])
        audit248.graph_bytes(dict(Key4=row))
        with self.assertRaises(AssertionError):
            audit248.graph_bytes(dict(Key4=dict(row,footprint=row['footprint']+row['buffer'])))


if __name__=='__main__':
    unittest.main()
