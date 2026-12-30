"""F245 CPU tests, including a check that benchmark arms cannot share the wrong weights."""
from unittest.mock import patch
import unittest

import numpy as np
import torch

import audit245
import path_combined as study


class Combined(unittest.TestCase):
    def test_thresholds(self):
        self.assertTrue(all(study.synthetic()))

    def test_weight_selection(self):
        model = torch.nn.Linear(1,1,bias=False).requires_grad_(False).eval()
        weights = {'Dense':{'weight':torch.tensor([[2.]])},'Recent':{'weight':torch.tensor([[3.]])}}
        with patch.object(study.key,'install',lambda model,arm,warps:model):
            for name,expected in [('Key4',3),('Dense',2),('Recent',3),('Dense',2)]:
                study.install(model,weights,name)
                self.assertEqual(model.weight.item(),expected)

    def test_windows(self):
        x = np.arange(study.T*488+1).astype('u1')
        y = study.windows(x,456)
        self.assertEqual(len(y),32*8192+1)
        self.assertEqual(y[-1],x[-1])
        with self.assertRaises(AssertionError):
            study.windows(x[:-1],456)

    def test_paired_bound(self):
        win,miss = [[1,0],[0,1]],[[0,1],[0,1]]
        def record(count,bits):
            return dict(scores=[win]*count+[miss]*(256-count),both=count,median=1,
                        text=dict(windows=[bits]*32))
        data = dict(Dense=record(210,.76),Recent=record(140,.75),Key4=record(192,.759))
        prior = dict(Dense=data['Dense'],Base=data['Recent'],Key4=data['Key4'])
        result = study.analyze(data,prior)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['vs']['Dense']['bpb'],-.001)
        self.assertEqual(result['vs']['Recent']['pair']['won'],52)
        data['Key4'] = record(192,.766)
        self.assertFalse(study.analyze(data,prior)['conditions']['text'])

    def test_work(self):
        trace = [torch.full((7296*2*4,4),4,dtype=torch.int32) for _ in range(16)]
        counts = study.prefill.work(trace)
        audit245.work(counts)
        with self.assertRaises(AssertionError):
            audit245.work(dict(counts,rank=counts['rank']+1))


if __name__=='__main__':
    unittest.main()
