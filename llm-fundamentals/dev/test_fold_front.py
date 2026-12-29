"""F223 synthetic CPU checks. No checkpoints or corpus required."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit220
import audit223 as audit
import fold_front as study
import fold_votes as prior
from story_normalized import Reader
from test_fold_votes import explicit


def clock(speedup=1.25):
    trials = [[dict(arm=k,seconds=(2**i)*(speedup if k=='Dense' else 1.),peak=8,resident=2)
               for k in order] for i,order in enumerate(study.ORDERS)]
    with study.readers() as f:
        return dict(trials=trials,summary=f.speed(trials))


def row(bits=1.,medium=80,far=10):
    return dict(text=dict(bpb=bits,windows=[bits]*32),medium=dict(both=medium),far=dict(both=far))


class FrontTests(unittest.TestCase):
    def test_budget(self):
        for n,expected in enumerate([[],[64],[96,32],[128,32,32],[128,43,43,42],
                                     [128,48,48,48,48],[128,52,51,51,51,51]]):
            self.assertEqual(study.allocation(n,'Front64'),expected)
            self.assertEqual(study.allocation(n,'Back64'),expected[::-1])
        for n in (0,1,2,3,4,6,7,8,16,20,32,45,62,63,64,126,127,128,300):
            for arm in study.VOTES:
                edges = study.boundaries(n,arm)
                self.assertEqual(edges[-1],128*n)
                if n:
                    np.testing.assert_array_equal(np.diff(edges),np.bincount(audit.labels(n*128,arm)))
                if arm=='Fold64':
                    self.assertEqual(edges,prior.boundaries(n,arm))
                if arm=='Fold128' and n:
                    np.testing.assert_array_equal(edges[-129:],np.arange(128*(n-1),128*n+1))

    def test_shapes_and_restoration(self):
        old = prior.ARMS,prior.direct_row,prior.ORDERS,prior.boundaries,prior.WIDTHS
        with study.readers() as f:
            for t in (128,384,2048,8192):
                for arm in study.VOTES:
                    work = f.work(t,arm)
                    audit.check_work(t,arm,work)
                    if arm.endswith('64'):
                        self.assertEqual(work,f.work(t,'Fold64'))
                    for w in (1,4):
                        study.check_layout(t,w,arm)
            self.assertEqual(f.work(8192,'Front64')['total']['slots'],19415040)
        self.assertEqual(prior.geometry.cache_info().currsize,0)
        self.assertEqual(old,(prior.ARMS,prior.direct_row,prior.ORDERS,prior.boundaries,prior.WIDTHS))
        self.assertRaises(ValueError,study.allocation,3,'Front32')
        self.assertRaises(ValueError,study.boundaries,-1,'Fold96')

    def test_fp64_forward_backward(self):
        rng = torch.Generator().manual_seed(223)
        with study.readers() as f, patch.object(audit220,'labels',audit.labels):
            for w in (1,4):
                t = 128*(w+6)
                z = torch.randn(1,t,1,3,4,generator=rng,dtype=torch.float64,requires_grad=True)
                grad = torch.randn(1,t,4,generator=rng,dtype=z.dtype)
                for arm in study.NEW:
                    a,b = f.attend(z,w,arm),explicit(z,w,arm)
                    torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-11)
                    x,y = (torch.autograd.grad(v,z,grad)[0] for v in (a,b))
                    torch.testing.assert_close(x,y,rtol=1e-11,atol=1e-11)
                    check = study.direct_row(z.detach()[0].numpy(),w,arm,t-37)
                    np.testing.assert_allclose(a.detach()[0,-37].numpy(),check,rtol=0,atol=1e-11)

    @torch.inference_mode()
    def test_real_rectangles(self):
        # Observe actual packed tensor shapes and legal scores including clipped bands.
        with study.readers() as f:
            for t,w in ((2048,1),(8192,4)):
                for arm in study.VOTES:
                    calls = []
                    def observe(q,k,v,attn_mask=None,is_causal=False):
                        self.assertEqual(k.shape,v.shape)
                        self.assertLess(k.size(2),t)
                        if is_causal:
                            self.assertIsNone(attn_mask)
                            slots = q.size(2)*(q.size(2)+1)//2
                            stored = 0
                        else:
                            self.assertEqual(attn_mask.shape,(q.size(0),1,128,k.size(2)))
                            slots = int(attn_mask.isfinite().sum())
                            stored = attn_mask.numel()*4
                        calls.append(((1 if is_causal else q.size(0))*q.size(2)*k.size(2),slots,stored))
                        return torch.zeros_like(q)
                    with patch.object(f.F,'scaled_dot_product_attention',observe):
                        f.attend(torch.zeros(2,t,4,3,4),w,arm)
                    work = f.cost(t,w,arm)
                    self.assertEqual(len(calls),2)
                    self.assertEqual(np.sum(calls,axis=0).tolist(),
                                     [work[k] for k in ('rectangles','slots','bias_bytes')])

    @torch.inference_mode()
    def test_first_band_and_late_fp32(self):
        rng = torch.Generator().manual_seed(2231)
        x = torch.randn(1,8192,2,3,16,generator=rng,dtype=torch.float32)
        x[:,:,:,1:] += .4
        with study.readers() as f:
            for w in (1,4):
                first,n = f.shape(8192,w)
                for arm in study.NEW:
                    y = f.attend(x,w,arm).numpy()[0]
                    for i in (839,8003,8191):
                        expected = study.direct_row(x.numpy()[0],w,arm,i)
                        np.testing.assert_allclose(y[i],expected,atol=1e-4,rtol=0)
                # Unaveraged means are still differences of adjacent FP32 sums.
                ids,inv,_ = f.geometry(n,first,'Front64',x.dtype,x.device)
                kv = x[0,:,:,1:]
                out = f.gather(kv,ids,inv)
                for j in range(4,n+1):
                    cols = j.bit_length()*64
                    original = kv[(j-1)*128:j*128]
                    torch.testing.assert_close(out[j-1,cols-128:cols],original,atol=.001,rtol=0)

    @torch.inference_mode()
    def test_reader_and_future(self):
        with study.readers() as f, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(223)
            m = Reader('Dense').eval()
            keys = list(m.state_dict())
            x = torch.randint(0,256,(2,1664))
            edit = x.clone()
            edit[0,1041:] = (edit[0,1041:]+167)%256
            dense = m(x)
            for arm in study.NEW:
                y = f.install(m,arm)(x)
                altered = m(edit)
                torch.testing.assert_close(y[:,:256],dense[:,:256],rtol=0,atol=1e-5)
                self.assertTrue(torch.equal(y[1],altered[1]))
                self.assertTrue(torch.equal(y[0,:1041],altered[0,:1041]))
                self.assertGreater(float((y-altered).abs().max()),.001)
                self.assertLess(max(f.late_checks(m,arm,x[0],i=1598)),1e-4)
            self.assertTrue(torch.equal(f.install(m,'Dense')(x),dense))
            self.assertEqual(list(m.state_dict()),keys)

    def test_decisions(self):
        seed = {a:row(bits=1.07) for a in study.TIMED}
        seed['Dense'],seed['Front64'] = row(medium=100,far=128),row(bits=1.05,far=0)
        records = {s:deepcopy(seed) for s in ('1461','1462')}
        clocks = {s:clock() for s in records}
        def verify(expected,joint):
            result = study.summary(records,clocks)
            self.assertEqual(result['decision'],expected)
            self.assertEqual(result['joint']['Front64'],joint)
            audit.check_summary(records,clocks,result)
        verify('success',True)
        clocks['1462'] = clock(1.249)
        verify('success',False)
        clocks['1462'] = clock()
        second = records['1462']
        second['Front64'] = row(bits=1.05,medium=79)
        verify('success',False)
        second['Front64'] = row(bits=1.051)
        verify('success',False)
        second['Front64'] = row(bits=1.05)
        for control in ('Fold64','Back64'):
            second[control] = row(bits=1.054)
            verify('negative',True)
            second[control] = row(bits=1.06)
            second[control]['text']['windows'] = [1.05]*31+[1.37]
            verify('inconclusive',True)
            second[control] = row(bits=1.07)
        result = study.summary(records,clocks)
        result['joint']['Front64'] = False
        self.assertRaises(AssertionError,audit.check_summary,records,clocks,result)

    def test_timing(self):
        d = clock()
        audit.check_clock(d)
        d['trials'][0].reverse()
        self.assertRaises(AssertionError,audit.check_clock,d)
        d = clock()
        d['summary']['Front64']['speedup'] = 9.
        self.assertRaises(AssertionError,audit.check_clock,d)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
