"""F244 geometry, synthetic numerical and CUDA graph tests."""
from collections import defaultdict
import unittest

import numpy as np
import torch

import audit244 as audit
import path_precision as study
import precision_kernel as kernel
from story_normalized import Reader


class Tests(unittest.TestCase):
    def test_all_lengths(self):
        self.assertEqual(list(audit.layouts()),[0]*992)
        for t in (100,2047,65536):
            with self.assertRaises(ValueError):
                kernel.layout(t,1)

    def test_disjoint(self):
        # Split four entries of the 32-wide ancestor. Follow each to
        # the last leaf while retaining the other side at every fork.
        starts = np.arange(4)+8192//32
        ends = np.arange(4)*32+8192+31
        trace = np.stack([starts,ends],axis=1)
        ids,w = audit.cover(8191,4,trace)
        self.assertEqual(int(w.sum()),8192)
        self.assertTrue(all(k in ids for k in ends))
        trace[0,1] = trace[1,1]
        with self.assertRaises(AssertionError):
            audit.cover(8191,4,trace)

    def test_rounded_means(self):
        torch.manual_seed(244)
        z = torch.randn(8192,4,3,64,dtype=torch.bfloat16)
        reference = audit.materialize(z)
        on_device = tuple(kernel.tree.levels(z[:,:,1:].reshape(64,128,4,2,64)))
        packed = torch.cat(tuple(reversed(on_device))).flatten(0,1)
        np.testing.assert_array_equal(reference[128:],packed.float().numpy())

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA only')
    @torch.inference_mode()
    def test_heads(self):
        torch.manual_seed(244)
        model = Reader('Dense').eval().cuda()
        x = torch.randint(256,(2,8192),device='cuda')
        obs = defaultdict(list)
        for arm in kernel.ARMS:
            audit.watch(model,arm,x,obs,[0,1,0,1],[2105,6875,8154,4500])
        self.assertLess(max(obs['rms']),.01)
        self.assertEqual(obs['paths'],[1.])
        self.assertGreater(min(obs['damage']),.001)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA only')
    @torch.inference_mode()
    def test_graphs(self):
        torch.manual_seed(244)
        model = Reader('Dense').eval().cuda()
        obs = defaultdict(list)
        for t in audit.LENGTHS:
            x = torch.randint(256,(2,t),device='cuda')
            for arm in kernel.ARMS:
                study.graph_checks(model,arm,x,obs)
        self.assertEqual(max(obs['graph']),0)
        self.assertEqual(max(obs['future']),0)
        self.assertGreater(min(obs['visible']),.001)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA only')
    @torch.inference_mode()
    def test_alternate_reduction(self):
        torch.manual_seed(244)
        model = Reader('Dense').eval().cuda()
        ids = torch.randint(256,(2,2,2,8192),dtype=torch.uint8)
        rows = [dict(first=449,target=6446,pair=['aab','baa']),
                dict(first=134,target=8089,pair=['abc','bac'])]
        a,m = study.names(model,'Key4',rows,ids,False)
        b,n = study.names(model,'Key4',rows,ids,True)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
        self.assertEqual(m,n)
        self.assertEqual(m['total'],2*4*3*4*4)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
