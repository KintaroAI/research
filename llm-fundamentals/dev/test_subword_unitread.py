"""F397 checks of length, direction, damage and paired threshold arithmetic."""
from unittest import TestCase,main

import numpy as np
import torch

import audit387
import audit397
import repairloss_terms as terms
import unitread_length as scale


class Slot(TestCase):
    def test_independent_length(self):
        torch.manual_seed(397)
        x = torch.randn(96,2,256)
        x[:,1] *= 20
        y = scale.normalize(x)
        self.assertEqual(y.dtype,torch.float32)
        self.assertTrue(torch.equal(y,y.half().float()))
        self.assertLess(float(abs(1-y.norm(dim=-1)).max()),.001)
        gram = scale.measures(x,y).reshape(12,8,2,3).numpy()
        audit397.check_geometry(gram,scale.stats(gram))

    def test_amplification(self):
        x = scale.normalize(torch.randn(96,2,256))
        distorted = scale.amplified(x)
        self.assertLess(float(abs(distorted.norm(dim=-1)-19.3).max()),.02)
        self.assertLess(float(abs(scale.normalize(distorted)-x).max()),.001)

    def test_malformed(self):
        x = torch.zeros(96,2,256)
        gram = scale.measures(x,scale.normalize(x)).numpy().reshape(12,8,2,3)
        with self.assertRaises(AssertionError):
            scale.stats(gram)
        x = torch.randn_like(x)
        altered = torch.flip(scale.normalize(x),dims=(1,))
        with self.assertRaises(AssertionError):
            scale.stats(scale.measures(x,altered).numpy())

    def test_paired_threshold(self):
        rng = np.random.default_rng(395)
        truth = np.zeros((64,8,8),dtype='i8')
        address = np.tile(np.arange(8),(64,1))
        address[1,2] = 7
        rates,counts = {},{}
        for label in scale.ALL:
            for suffix in ('','Unit'):
                k = label+suffix
                pred = truth.copy()
                if k=='Latent':
                    pred[:,:,1:] = 1
                elif k not in ('Unchanged','LatentUnit'):
                    pred[:,:,0] = rng.integers(2,size=(64,8))
                _,counts[k] = audit387.record(address,pred,truth,truth)
                _,rates[k] = terms.score(address,pred,truth,truth)
        summary = scale.compare(rates)
        self.assertEqual(summary['decision'],'success')
        audit397.check_bounds(counts,summary)
        rates['LatentUnit'] = (rates['Latent']+rates['Unchanged'])*.5
        self.assertEqual(scale.compare(rates)['decision'],'negative')


if __name__=='__main__':
    main()
