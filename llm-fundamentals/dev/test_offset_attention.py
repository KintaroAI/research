"""F215. CPU fixtures independent of the saved readers and text."""
import math
import unittest
from unittest.mock import patch

import torch

import crossed
import offset_attention as offset
from test_local_span import deterministic_cpu


def reference(z,prior,arm):
    """Materialize each original position, expanding representatives, without log bias."""
    parts=[]
    b,t,h,_,d=z.shape
    for start in range(0,t,128):
        end=min(t,start+128)
        cut=max(0,start-prior*128) if arm!='Dense' else 0
        q=z[:,start:end,:,0].transpose(1,2)
        kv=z[:,:end,:,1:]
        if cut and arm!='Wide4':
            groups=kv[:,:cut].reshape(b,8,cut//8,h,2,d)
            kind=arm.removesuffix('Log')
            if kind=='Mean':
                votes=groups.mean(2)
            elif kind=='Middle':
                votes=groups[:,:,cut//16]
            elif kind=='First':
                votes=kv[:,:8]
            elif kind=='Recent':
                votes=kv[:,cut-8:cut]
            elif kind=='Zero':
                votes=torch.zeros_like(kv[:,:8])
            else:
                raise ValueError(arm)
            kv=torch.cat([votes.repeat_interleave(cut//8,dim=1),kv[:,cut:]],1)
        k,v=kv.transpose(1,2).unbind(3)
        visible=torch.arange(end)[None,:]<=torch.arange(start,end)[:,None]
        if arm=='Wide4':
            visible[:,:cut]=False
        scores=(q@k.transpose(-1,-2))/math.sqrt(d)
        scores=scores.masked_fill(~visible,-torch.inf)
        weights=(scores-scores.amax(-1,keepdim=True)).exp()
        if cut and arm!='Wide4' and not arm.endswith('Log'):
            weights=torch.cat([weights[...,:cut]/(cut//8),weights[...,cut:]],-1)
        parts.append(((weights/weights.sum(-1,keepdim=True))@v).transpose(1,2))
    return torch.cat(parts,1).flatten(2)


def checks():
    """Check batches, heads, whole and partial blocks and exact ragged boundaries."""
    fwd=back=leak=0.
    response=math.inf
    rng=torch.Generator().manual_seed(215)
    with deterministic_cpu():
        for prior,b,h in ((1,2,2),(4,1,1)):
            t=(prior+3)*128+23
            z=torch.randn(b,t,h,3,4,generator=rng,dtype=torch.float64,requires_grad=True)
            seed=torch.randn(b,t,h*4,generator=rng,dtype=z.dtype)
            i=t-101
            future=z.detach().clone()
            future[:,i+1:]*=-11.
            present=z.detach().clone()
            present[:,i,:,2]+=200.
            for arm in offset.ARMS:
                y=offset.attend(z,prior,arm)
                expected=reference(z,prior,arm)
                a=torch.autograd.grad(y,z,seed)[0]
                bgrad=torch.autograd.grad(expected,z,seed)[0]
                torch.testing.assert_close(y,expected,rtol=1e-11,atol=1e-11)
                torch.testing.assert_close(a,bgrad,rtol=1e-11,atol=1e-11)
                with torch.no_grad():
                    fwd=max(fwd,float((y-expected).abs().max()))
                    back=max(back,float((a-bgrad).abs().max()))
                    leak=max(leak,float((offset.attend(future,prior,arm)[:,:i+1]-y[:,:i+1]).abs().max()))
                    response=min(response,float((offset.attend(present,prior,arm)[:,i]-y[:,i]).abs().max()))
    return dict(fixtures=2*len(offset.ARMS),forward=fwd,backward=back,future=leak,response=response)


class TestOffset(unittest.TestCase):
    def test_expanded_dense_and_future_edits(self):
        result=checks()
        self.assertEqual(result['fixtures'],24)
        self.assertEqual(result['future'],0.)
        self.assertGreater(result['response'],1e-5)

    def test_disjoint_absolute_addresses(self):
        # The first excluded position is 0. The last one is cut-1.
        n=62
        kv=torch.arange(n*128,dtype=torch.float64).reshape(-1,1,1,1).expand(-1,2,2,3)
        cut=torch.arange(1,n+1)[:,None]*128
        j=torch.arange(8)[None,:]
        for arm in offset.MODES:
            out,logs=offset._remote(kv,n,arm)
            ids={'First':j.expand(n,8),'Recent':cut-8+j,'Middle':(2*j+1)*(cut//16),
                 'Zero':torch.zeros(n,8),'Mean':(2*j+1)*(cut//16)-.5}[arm.removesuffix('Log')]
            self.assertTrue(((ids>=0)&(ids<cut)).all())
            self.assertTrue(torch.equal(out,ids[:,:,None,None,None].double().expand_as(out)))
            if arm.endswith('Log'):
                torch.testing.assert_close(logs.exp(),cut[:,0].double()/8)
            else:
                self.assertIsNone(logs)

    def test_no_missing_votes_and_weighted_means(self):
        rng=torch.Generator().manual_seed(972)
        z=torch.randn(1,390,2,3,4,generator=rng,dtype=torch.float64)
        # If all keys in a group coincide, the weighted mean value is exact.
        z[:,:128,:,1]=z[:,::16,:,1][:,:8].repeat_interleave(16,1)
        y=crossed.attend(z,'dense')
        for arm in offset.MODES:
            x=offset.attend(z,1,arm)
            torch.testing.assert_close(x[:,:256],y[:,:256],atol=1e-12,rtol=0.)
            if arm=='MeanLog':
                torch.testing.assert_close(x[:,:384],y[:,:384],atol=1e-12,rtol=0.)
            if arm=='Mean':
                self.assertGreater(float((x[:,256:384]-y[:,256:384]).abs().max()),.01)

    def test_long_batch_closed_form(self):
        # Lengths and batches of F210. Scalar heads to keep the CPU check small.
        for n,t,w in ((2,8192,1),(8,2048,4)):
            z=torch.zeros(n,t,1,3,1,dtype=torch.float64)
            rows=torch.arange(1,n+1,dtype=z.dtype).reshape(-1,1)
            z[:,:,0,2,0]=rows
            i=torch.arange(t,dtype=z.dtype)
            cut=((i//128-w)*128).clamp_min(0)
            local=i+1-cut
            for arm in ('MeanLog','Zero','ZeroLog','RecentLog'):
                y=offset.attend(z,w,arm)[:,:,0]
                count=cut if arm.endswith('Log') else 8*(cut>0)
                ratio=local/(local+count) if arm.startswith('Zero') else torch.ones_like(i)
                torch.testing.assert_close(y,rows*ratio,atol=1e-11,rtol=0.)

    def test_layer_masks_packed_hooks_and_restore(self):
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            torch.random.default_generator.manual_seed(215)
            from story_normalized import Reader
            m=Reader('Dense').eval()
            keys=tuple(m.state_dict())
            tokens=torch.arange(671)[None,:]%256
            hooks=[]
            def record(layer,inputs,result):
                hooks.append(result.shape[-1])
            m.layers[0].qkv.register_forward_hook(record)
            orig=m(tokens)
            for layers,chosen in ((1,(1,)),((False,False,False,True),(4,)),((1,2,3),(1,2,3)),(None,(1,2,3,4))):
                offset.install(m,'MeanLog',layers)
                self.assertEqual([x.offset_prior for x in m.layers],[1,1,1,4])
                self.assertEqual(tuple(i for i,l in enumerate(m.layers,1) if l.offset_arm=='MeanLog'),chosen)
                y=m(tokens)
                torch.testing.assert_close(y[:,:256],orig[:,:256],rtol=0.,atol=1e-5)
                self.assertTrue(y.isfinite().all())
                self.assertFalse(torch.equal(y,orig))
            self.assertTrue(torch.equal(offset.install(m,'Dense')(tokens),orig))
            self.assertEqual(tuple(m.state_dict()),keys)
            self.assertEqual(hooks,[768]*6)

    def test_accounting(self):
        for w in (1,4):
            for t in (1,128,255,256,257,640,641,2048,8192,8197):
                cuts=[max(0,(i//128-w)*128) for i in range(t)]
                rows=sum(i+1-cut for i,cut in enumerate(cuts))
                extra=8*sum(c>0 for c in cuts)
                blocks=len(set(cuts))-1
                for arm in offset.MODES:
                    c=offset.cost(t,w,arm)
                    self.assertEqual(c['causal_slots'],rows+extra)
                    self.assertEqual(c['attention_macs'],128*(rows+extra))
                    self.assertEqual(c['remote_pairs'],blocks*8)
                    self.assertEqual(c['mean_source_rows'],max(cuts) if arm.startswith('Mean') else 0)
                    self.assertEqual(c['log_counts'],blocks if arm.endswith('Log') else 0)
        self.assertEqual(offset.slots('Wide4',8192),9240576)
        self.assertEqual(offset.slots('MeanLog',8192),9491456)
        self.assertEqual(offset.slots('RecentLog',2048),2204672)
        self.assertEqual(offset.slots('First',8192,4),9240576+8*(8192-640))
        self.assertEqual(offset.slots('Mean',8192,()),9240576)

    def test_packed_strided_fp32(self):
        rng=torch.Generator().manual_seed(31415)
        x=torch.randn(2,784,4,3,64,generator=rng)
        z=x[:,1:,::2]
        for arm in ('MeanLog','RecentLog','Middle'):
            expected=reference(z.double(),4,arm)
            for data in (z,z.contiguous().flatten(2)):
                y=offset.attend(data,4,arm)
                torch.testing.assert_close(y.double(),expected,atol=2e-6,rtol=2e-6)

    def test_sparse_call_shapes_and_bytes(self):
        # Intercept before SDPA to count actual rectangles and mask storage.
        for b,t,w in ((2,8192,4),(8,2048,1),(1,643,4),(1,805,4)):
            z=torch.zeros(b,t,4,3,8)
            for arm in ('First','MeanLog'):
                calls=[]
                def inspect(q,k,v,attn_mask=None,is_causal=False):
                    self.assertEqual(k.shape,v.shape)
                    self.assertEqual(k.shape[:2],q.shape[:2])
                    self.assertLessEqual(k.shape[-2],(1+w)*128+8)
                    self.assertEqual(q.stride(-1),1)
                    self.assertEqual(k.stride(-1),1)
                    self.assertTrue(is_causal != (attn_mask is not None))
                    lanes=math.prod(q.shape[:-1])*k.shape[2]
                    bias=0 if attn_mask is None else attn_mask.numel()*4
                    packed=0 if attn_mask is None else k.numel()*8
                    calls.append((lanes,bias,packed))
                    return torch.zeros_like(q)
                with patch.object(offset.F,'scaled_dot_product_attention',inspect):
                    offset.attend(z,w,arm)
                c=offset.cost(t,w,arm,d=8)
                self.assertEqual(len(calls),c['calls'])
                self.assertEqual(sum(x[0] for x in calls),b*4*c['rectangle_per_head'])
                self.assertEqual(sum(x[1] for x in calls),c['shared_bias_bytes'])
                self.assertEqual(max(x[2] for x in calls),b*4*c['packed_kv_peak_bytes'])

    def test_invalid_requests(self):
        for layers in ((1,1),(0,),(5,),('1',)):
            with self.assertRaises(ValueError):
                offset.slots('Mean',8192,layers)
        with self.assertRaises(ValueError):
            offset.attend(torch.zeros(1,1,1024),1,'Zero')
        with self.assertRaises(ValueError):
            offset.slots('BadArm',128)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
