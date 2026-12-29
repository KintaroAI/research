"""F220 synthetic CPU tests. No learned checkpoints or natural inputs."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit220
import crossed
import fold_votes as f
from story_normalized import Reader


def explicit(z,w,arm):
    """Replace every old position by its group's mean and keep a dense score for it."""
    b,t,h,_,d = z.shape
    values = []
    for start in range(0,t,128):
        stop = start+128
        c = max(0,start-128*w)
        q = z[:,start:stop,:,0].transpose(1,2)
        kv = z[:,:stop,:,1:]
        if c:
            ids = torch.from_numpy(audit220.labels(c,arm))
            count = ids.bincount()
            groups = z.new_zeros((b,len(count),h,2,d))
            groups.index_add_(1,ids,kv[:,:c])
            groups = groups/count[None,:,None,None,None]
            kv = torch.cat((groups[:,ids],kv[:,c:]),1)
        k,v = kv.transpose(1,2).unbind(3)
        allowed = torch.arange(stop)[None,:]<=torch.arange(start,stop)[:,None]
        scores = ((q@k.transpose(-1,-2))/math.sqrt(d)).masked_fill(~allowed,-torch.inf)
        p = (scores-scores.max(-1,keepdim=True).values).exp()
        if c and arm=='Unit32':
            p = torch.cat((p[...,:c]/count[ids],p[...,c:]),-1)
        values.append(((p/p.sum(-1,keepdim=True))@v).transpose(1,2))
    return torch.cat(values,1).flatten(2)


def rows(wins=100,bits=1.):
    return dict(text=dict(bpb=bits,windows=[bits]*32),medium=dict(both=wins))


class FoldTests(unittest.TestCase):
    def test_partitions_and_counts(self):
        for arm in f.ARMS:
            self.assertEqual(f.boundaries(0,arm),[0])
            for n in range(1,63):
                cuts = f.boundaries(n,arm)
                sizes = np.diff(cuts)
                labels = audit220.labels(128*n,arm)
                np.testing.assert_array_equal(sizes,np.bincount(labels))
                self.assertEqual(sizes.sum(),128*n)
                self.assertGreater(sizes.min(),0)
            for t in (128,256,384,2048,8192):
                audit220.check_work(t,arm,f.work(t,arm))
            for t in (2048,8192):
                for w in (1,4):
                    f.check_layout(t,w,arm)
        for k in (8,32,64):
            self.assertEqual(f.work(8192,f'Fold{k}'),f.work(8192,f'Uniform{k}'))
        self.assertEqual(f.work(8192,'Unit32'),f.work(8192,'Fold32'))
        self.assertGreater(np.ptp(np.diff(f.boundaries(5,'Uniform32'))),0)
        self.assertEqual(f.work(8192,'Fold32')['total']['slots'],14327808)

    def test_dense_fp64_forward_backward(self):
        rng = torch.Generator().manual_seed(220)
        for w in (1,4):
            t = 128*(w+6)
            z = torch.randn(1,t,1,3,4,generator=rng,dtype=torch.float64,requires_grad=True)
            vector = torch.randn(1,t,4,generator=rng,dtype=z.dtype)
            for arm in f.ARMS:
                expected = explicit(z,w,arm)
                actual = f.attend(z,w,arm)
                torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-11)
                a,b = (torch.autograd.grad(out,z,vector)[0] for out in (actual,expected))
                torch.testing.assert_close(a,b,atol=1e-11,rtol=1e-11)
                ref = f.direct_row(z.detach()[0].numpy(),w,arm,t-41)
                np.testing.assert_allclose(ref,actual.detach().numpy()[0,-41],atol=1e-11,rtol=0)

    def test_mass_and_masks(self):
        # With equal logits, all counted means recover the complete cumulative mean.
        for t,w in ((2048,4),(8192,1)):
            z = torch.zeros(2,t,2,3,1,dtype=torch.float64)
            i = torch.arange(t,dtype=z.dtype)
            base = torch.arange(4,dtype=z.dtype).reshape(2,1,2)*10000
            z[:,:,:,2,0] = base+i[None,:,None]
            expected = base+i[None,:,None]/2
            for arm in ('Fold8','Uniform32','Fold64','Unit32'):
                y = f.attend(z,w,arm)
                if arm=='Unit32':
                    torch.testing.assert_close(y[:,:256],expected[:,:256],atol=1e-10,rtol=0)
                    self.assertGreater(float((y[:,-1]-expected[:,-1]).abs().max()),100)
                else:
                    torch.testing.assert_close(y,expected,atol=1e-9,rtol=1e-11)

    def test_future_packed_and_cross_row(self):
        rng = torch.Generator().manual_seed(729)
        z = torch.randn(2,1024,2,3,64,dtype=torch.float64,generator=rng)
        for w,arm in ((1,'Fold32'),(4,'Uniform64'),(4,'Unit32')):
            x = z.flatten(2)
            y = f.attend(x,w,arm)
            changed = x.clone()
            changed[0,906:] *= -11
            late = f.attend(changed,w,arm)
            self.assertTrue(torch.equal(late[0,:906],y[0,:906]))
            self.assertTrue(torch.equal(late[1],y[1]))
            self.assertGreater(float((late[0,906:]-y[0,906:]).abs().max()),.01)
            expected = explicit(z,w,arm)
            torch.testing.assert_close(y,expected,rtol=1e-11,atol=1e-11)

    @torch.inference_mode()
    def test_late_fp32_with_shifted_keys_and_values(self):
        # Nonzero mean stresses cancellation between neighboring prefix sums.
        rng = torch.Generator().manual_seed(220)
        x = torch.randn(1,8192,2,3,64,generator=rng,dtype=torch.float32)
        x[:,:,:,1:] += .4
        z = x.numpy()[0]
        for arm in f.ARMS:
            for w in (1,4):
                y = f.attend(x,w,arm).numpy()[0]
                for i in (839,8003,8191):
                    np.testing.assert_allclose(y[i],f.direct_row(z,w,arm,i),atol=1e-4,rtol=0)

    def test_real_rectangles(self):
        for b,t,w,arm in ((2,8192,1,'Fold32'),(2,8192,4,'Uniform64'),(8,2048,4,'Unit32')):
            calls = []
            def observe(q,k,v,attn_mask=None,is_causal=False):
                self.assertEqual(k.shape,v.shape)
                self.assertEqual(q.shape[:2],k.shape[:2])
                self.assertEqual(q.stride(-1),1)
                self.assertEqual(k.stride(-1),1)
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
            z = torch.zeros(b,t,4,3,4)
            with patch.object(f.F,'scaled_dot_product_attention',observe):
                f.attend(z,w,arm)
            self.assertEqual(len(calls),2)
            work = f.cost(t,w,arm)
            self.assertEqual(np.sum(calls,axis=0).tolist(),[work['rectangles'],work['slots'],work['bias_bytes']])

    @torch.inference_mode()
    def test_normalized_reader_and_late_query(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(220)
            m = Reader('Dense').eval()
            keys = list(m.state_dict())
            x = torch.randint(0,256,(1,1152))
            dense = m(x)
            for arm in ('Fold32','Uniform64','Unit32'):
                y = f.install(m,arm)(x)
                torch.testing.assert_close(y[:,:256],dense[:,:256],rtol=0,atol=1e-5)
                self.assertFalse(torch.equal(y,dense))
                err = f.late_checks(m,arm,x[0],i=1090)
                self.assertLess(max(err),1e-4)
                self.assertEqual([len(b.qkv._forward_hooks) for b in m.layers],[1]*4)
            f.install(m,'MeanMass')(x)
            self.assertTrue(torch.equal(f.install(m,'Dense')(x),dense))
            self.assertEqual(list(m.state_dict()),keys)

    def test_independent_quality_and_decisions(self):
        seed = {a:rows() for a in (*f.ARMS,'Dense','MeanMass','Search','Wide4')}
        seed['Uniform32'] = rows(bits=1.02)
        seed['Fold32'] = rows(wins=80)
        models = {'1461':seed,'1462':seed.copy()}
        def check(status,joint):
            result = f.summary(models)
            audit220.check_summary(models,result)
            self.assertEqual(result['decision'],status)
            self.assertEqual(result['joint']['Fold32'],joint)
        check('success',True)
        models['1462']['Fold32'] = rows(wins=79)
        check('success',False)
        models['1462']['Fold32'] = rows(wins=80,bits=1.051)
        models['1462']['Uniform32'] = rows(bits=1.08)
        check('success',False)
        models['1462']['Fold32'] = rows(wins=80,bits=1.079)
        check('negative',False)
        models['1462']['Fold32'] = rows(wins=80)
        models['1462']['Uniform32'] = rows(bits=1.01)
        models['1462']['Uniform32']['text']['windows'] = [1.]*31+[1.32]
        check('inconclusive',True)

    def test_reverse_timing(self):
        trials = [[dict(arm=k,seconds=(1+i/10)*(2 if k=='Dense' else 1),peak=8,resident=2)
                   for k in order] for i,order in enumerate(f.ORDERS)]
        summary = f.speed(trials)
        self.assertEqual(summary['Fold32']['speedup'],2.)
        audit220.check_clock(dict(trials=trials,summary=summary))
        trials[0].reverse()
        with self.assertRaises(AssertionError):
            f.speed(trials)

    def test_bad_inputs(self):
        for args in ((129,1),(1,4),(128,3)):
            with self.assertRaises(ValueError):
                f.shape(*args)
        with self.assertRaises(ValueError):
            f.boundaries(1,'Uniform0')
        with self.assertRaises(ValueError):
            f.attend(torch.zeros(1,256,4,3,8,dtype=torch.float16),1,'Unit32')


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
