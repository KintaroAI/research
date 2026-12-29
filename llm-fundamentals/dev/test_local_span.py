"""F210 synthetic FP64 checks against an explicit mask. CPU only."""
from contextlib import contextmanager
import math
import unittest
from unittest.mock import patch

import torch

import local_span as local

WIDTHS = (1,2,4,8)


def reference(z, prior):
    """Direct score matrix used only on short independent fixtures."""
    q,k,v = z.transpose(1,2).unbind(3)
    i = torch.arange(z.size(1))
    lo = ((i//128-prior)*128).clamp_min(0)
    keep = (i[None,:] >= lo[:,None]) & (i[None,:] <= i[:,None])
    score = (q@k.transpose(-2,-1))/math.sqrt(q.size(-1))
    probabilities = score.masked_fill(~keep,-torch.inf).softmax(-1)
    return (probabilities@v).transpose(1,2).flatten(2)


@contextmanager
def deterministic_cpu():
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(previous,warn_only=warn)
        torch.set_num_threads(threads)


def gradients(prior, n, batch=2, heads=2, dim=8):
    rng = torch.Generator().manual_seed(210+n)
    x = torch.randn(batch,n,heads,3,dim,generator=rng,dtype=torch.float64,requires_grad=True)
    grad = torch.randn(batch,n,heads*dim,generator=rng,dtype=x.dtype)
    y = local.span(x,prior)
    z = reference(x,prior)
    a = torch.autograd.grad(y,x,grad)[0]
    b = torch.autograd.grad(z,x,grad)[0]
    torch.testing.assert_close(y,z,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(a,b,atol=1e-11,rtol=1e-11)
    repeat = local.span(x,prior)
    assert torch.equal(repeat,y)
    assert torch.equal(torch.autograd.grad(repeat,x,grad)[0],a)
    return float((y-z).detach().abs().max()),float((a-b).abs().max())


def boundaries(prior):
    # Check both sides of the cut inside the first window to lose a block.
    i = (prior+1)*128+17
    n = i+128+43
    rng = torch.Generator().manual_seed(310+prior)
    x = torch.randn(1,n,2,3,8,generator=rng,dtype=torch.float64,requires_grad=True)
    y = local.span(x,prior)
    grad = torch.autograd.grad(y[0,i].sum(),x)[0]
    assert not grad[:,:128].count_nonzero() and not grad[:,i+1:].count_nonzero()
    assert (grad[:,128:i+1,:,2] > 0).all()
    with torch.no_grad():
        future = x.clone()
        future[:,i+1:] *= -4
        late = (local.span(future,prior)[:,:i+1]-y[:,:i+1]).abs().max()
        past = x.clone()
        past[:,:128] *= -4
        hidden = (local.span(past,prior)[:,i]-y[:,i]).abs().max()
        visible = x.clone()
        visible[:,128,:,2] += 100.
        damage = (local.span(visible,prior)[:,i]-y[:,i]).abs().max()
        assert late == 0 and hidden == 0 and damage > 1e-5
        return float(late),float(hidden),float(damage)


def checks():
    """Short numeric summary suitable for a CPU setup record."""
    with deterministic_cpu():
        forward, backward, future, outside, response = [],[],[],[],[]
        for prior in WIDTHS:
            for n in ((prior+1)*128+1,(prior+3)*128,(prior+3)*128+23):
                dy,dx = gradients(prior,n)
                forward.append(dy)
                backward.append(dx)
            gap,hidden,edit = boundaries(prior)
            future.append(gap)
            outside.append(hidden)
            response.append(edit)
        dy,dx = gradients(1,512,heads=4,dim=64)
        forward.append(dy)
        backward.append(dx)
        return dict(fixtures=len(forward),forward=max(forward),backward=max(backward),
                    future=max(future),outside=max(outside),response=min(response))


class SpanTests(unittest.TestCase):
    def test_fp64_forward_backward_and_causality(self):
        r = checks()
        self.assertLess(r['forward'],1e-11)
        self.assertLess(r['backward'],1e-11)

    def test_no_padding_or_cross_row_votes(self):
        # With zero scores each answer is the mean of a contiguous integer range.
        with deterministic_cpu():
            for n in (1,127,128,129,257,8192,8197):
                i = torch.arange(n,dtype=torch.float64)
                offsets = torch.tensor([[0.,5.],[100.,120.]],dtype=i.dtype)
                z = torch.zeros(2,n,2,3,2,dtype=i.dtype)
                z[:,:,:,2,0] = offsets[:,None,:]+i[None,:,None]
                z[:,:,:,2,1] = 1.
                for w in (0,)+WIDTHS:
                    y = local.span(z,w).reshape(2,n,2,2)
                    lo = (i//128-w).clamp_min(0)*128
                    want = offsets[:,None,:]+((i+lo)/2)[None,:,None]
                    torch.testing.assert_close(y[...,0],want,atol=1e-10,rtol=1e-12)
                    torch.testing.assert_close(y[...,1],torch.ones_like(want),atol=1e-12,rtol=0.)
                    self.assertEqual(local.cost(n,w)['causal_slots'],int((i-lo+1).sum()))

    def test_packed_interface_and_strides(self):
        with deterministic_cpu():
            rng = torch.Generator().manual_seed(211)
            z = torch.randn(2,543,4,3,64,generator=rng,dtype=torch.float64)
            z = z[:,1:,::2]
            expected = reference(z,2)
            for x in (z,z.contiguous().flatten(2)):
                torch.testing.assert_close(local.span(x,2),expected,atol=1e-11,rtol=1e-11)

    def test_calls_and_window_views(self):
        with deterministic_cpu():
            z = torch.zeros(2,8192,4,3,8,dtype=torch.float64)
            for n in (100,1152,8192,8161):
                for w in WIDTHS:
                    shapes = []
                    def probe(q,k,v):
                        shapes.append((q.shape,k.shape,k.stride()))
                        self.assertEqual(k.shape,v.shape)
                        self.assertEqual(q.stride(-1),1)
                        self.assertEqual(k.stride(-1),1)
                        return torch.zeros_like(q)
                    with patch.object(local,'_read',probe):
                        local.span(z[:,:n],w)
                    costs = local.cost(n,w)
                    self.assertEqual(len(shapes),costs['calls'])
                    lanes = sum(q[0]*q[1]*q[2]*k[2] for q,k,_ in shapes)
                    self.assertEqual(lanes,2*4*costs['rectangle_per_head'])
                    if n == 8192:
                        self.assertEqual(len(shapes),2)
                        q,k,stride = shapes[1]
                        self.assertEqual(tuple(q),(64-w,8,128,8))
                        self.assertEqual(k[2],128*(1+w))
                        self.assertEqual(stride[0],128*stride[2])

    def test_install_keeps_hooks_and_weights(self):
        from crossed import Reader
        with deterministic_cpu(), torch.random.fork_rng(devices=[]):
            model = Reader('Dense').double()
            original = list(model.state_dict())
            ids = torch.arange(250).reshape(1,-1)
            hits = []
            handle = model.layers[0].qkv.register_forward_hook(lambda mod,args,z:hits.append(z.shape))
            with torch.no_grad():
                before = model(ids)
                local.install(model,1)
                after = model(ids)
            handle.remove()
            self.assertEqual(len(hits),2)
            self.assertEqual(original,list(model.state_dict()))
            torch.testing.assert_close(before,after,rtol=1e-11,atol=1e-11)

    def test_invalid(self):
        for bad in (-1,1.,True):
            with self.assertRaises(ValueError):
                local.span(torch.empty(1,128,1,3,64),bad)
        for shape in ((1,0,192),(1,6,125),(1,7,2,1,64),(1,8)):
            with self.assertRaises(ValueError):
                local.span(torch.empty(shape),1)


if __name__ == '__main__':
    unittest.main()
