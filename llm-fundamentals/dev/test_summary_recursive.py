"""CPU checks for the two-level interval codec and the boundary-only scorer."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import crossed
import latent_codec as codec
import latent_recipient as recipient
import summary_recursive as work


class IntervalTests(unittest.TestCase):
    def test_boundaries(self):
        x = np.arange(257,dtype='i4')
        text,labels = work.boundaries(x,128)
        self.assertEqual(text.shape,(2,128))
        np.testing.assert_array_equal(labels,[[64,128],[192,256]])
        self.assertFalse(np.shares_memory(labels,text))

    def test_exchange(self):
        x = torch.arange(12).view(-1,1)
        report = work.exchange(x,4)
        self.assertTrue(torch.equal(report[:4],x[8:]))
        self.assertTrue(torch.equal(report[4:],x[:8]))
        self.assertTrue(torch.equal(report%4,x%4))
        with self.assertRaises(AssertionError):
            work.exchange(x,5)

    def test_bits_and_equality(self):
        with tempfile.TemporaryDirectory() as t:
            payload = Path(t)/'bits.bin'
            x = torch.randn(6,256)
            y = work.archive(payload,x,False)
            self.assertEqual(payload.stat().st_size,6144)
            self.assertTrue(torch.equal(x,y))
            self.assertTrue(torch.equal(x,work.archive(payload,x,True)))
            payload.write_bytes(payload.read_bytes()[:-1])
            with self.assertRaises(AssertionError):
                work.archive(payload,x,True)

    @torch.no_grad()
    def test_interval(self):
        torch.manual_seed(198)
        src = crossed.Reader('Dense')
        first = codec.init('Ordered')
        second = codec.init('Ordered',1982)
        models = src,first,recipient.init(),torch.randn(256),torch.tensor(2.)
        stats = torch.randn(256),torch.tensor(4.)
        x = torch.randint(256,(3,128))
        def read(x):
            original,child = work.source(models,x)
            root = second.encode(work.standardize(child,stats))
            rec = work.expand(second,root,stats)
            restored,pred = work.children(models,rec)
            self.assertEqual(tuple(root.shape),(6,256))
            self.assertEqual(tuple(pred.shape),(6,8,8))
            self.assertEqual(tuple(restored.shape),(6,8,8,256))
            return work.upper(models,original),work.upper(models,restored)
        with patch.object(work,'T',128):
            direct,out = read(x)
            expected = src(x)[:,63::64,:].reshape(-1,256)
            torch.testing.assert_close(direct,expected,atol=1e-4,rtol=1e-5)
            x[:,64:] = 255-x[:,64:]
            _,edited = read(x)
            torch.testing.assert_close(out[::2],edited[::2],atol=1e-5,rtol=1e-5)
            self.assertFalse(torch.equal(out[1::2],edited[1::2]))

    def test_scores(self):
        hit = np.zeros((2,8,8),dtype='u1')
        y = hit.copy()
        y[0,2,1] = 200
        scores = work.byte_scores(hit,y)
        self.assertEqual((scores['byte'],scores['exact8'],scores['exact64']),(127/128,15/16,.5))
        self.assertEqual(scores['child_slots'][2],15/16)
        self.assertEqual(scores['positions'][2][1],.5)
        target = torch.ones(2,8,8,256)
        arr,err = work.hidden_scores(2*target,target)
        self.assertEqual(err['relative'],1.)
        np.testing.assert_array_equal(arr,np.ones((2,8,2)))

    def test_conditions(self):
        def outcome(state,accuracy,bpb):
            return dict(state=dict(mse=state),words=dict(byte=accuracy),
                        reverse=dict(mse=1.),reassigned=dict(byte=.12),boundary=dict(bpb=bpb))
        results = dict(Children=dict(words=dict(child_slots=[.99]*8),boundary=dict(agree=.85)),
                       Mean=outcome(.65,.3,7.),Set=outcome(.5,.35,6.),Ordered=outcome(.4,.55,4.))
        self.assertEqual(work.decision(results)['decision'],'success')
        results['Ordered']['boundary']['bpb'] = 7.
        self.assertEqual(work.decision(results)['decision'],'inconclusive')
        results['Ordered']['state']['mse'] = .5
        self.assertEqual(work.decision(results)['decision'],'negative')
        results['Children']['words']['child_slots'][2] = .94
        self.assertEqual(work.decision(results)['decision'],'inconclusive')


if __name__=='__main__':
    unittest.main()
