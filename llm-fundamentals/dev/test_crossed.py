"""Oracle checks on tiny inputs for F143."""
import unittest
import torch
import torch.nn.functional as F

import crossed as c


def reference(qkv, block, use_history):
    # Deliberately iterate over queries. No prefix sums and no attention mask.
    b, t, h, _, d = qkv.shape
    out = []
    for i in range(t):
        m = i//block
        q = qkv[:, i, :, 0]
        empty = torch.zeros_like(qkv[:, 0, :, 1:])
        memory = []
        span = 1
        while span < t//block:
            hi, lo = max(m-span, 0), max(m-span*2, 0)
            if hi > lo and use_history:
                memory.append(qkv[:, lo*block:hi*block, :, 1:].mean(1))
            else:
                memory.append(empty)
            span *= 2
        if m == 0:
            memory.extend([empty]*block)
        past = qkv[:, max(m-1, 0)*block:i+1, :, 1:]
        keys, values = torch.cat([torch.stack(memory, 1), past], dim=1).unbind(3)
        att = ((keys*q[:, None]).sum(-1)/d**.5).softmax(1)
        out.append((att.unsqueeze(-1)*values).sum(1))
    return torch.stack(out, 1).reshape(b, t, h*d)


def error(y, oracle, inputs):
    a = torch.randn_like(y)
    def jac(fn):
        return torch.autograd.grad(fn, inputs, a)
    return max(float((v.detach()-w.detach()).abs().max())
               for v, w in zip((y, *jac(y)), (oracle, *jac(oracle))))


def checks():
    torch.manual_seed(143)
    projection, attention = [], []
    for ni, no in ((8, 24), (8, 8), (8, 32), (32, 8)):
        layer = c.Projection(ni, no, 2).double()
        x = torch.randn(2, 5, ni, dtype=torch.float64, requires_grad=True)
        full = torch.block_diag(*layer.weight.unbind())
        projection.append(error(layer(x), x @ full, (x, layer.weight)))
    for n in (2, 3, 5, 8):
        for flag in ('tree', 'local'):
            x = torch.randn(2, n*3, 2, 3, 4, dtype=torch.float64, requires_grad=True)
            attention.append(error(c.attend(x, flag, 3), reference(x, 3, flag=='tree'), (x,)))
    return projection, attention


class TestCrossed(unittest.TestCase):
    def test_gradient(self):
        self.assertLess(max(map(max, checks())), 1e-8)

    def test_interval_coverage(self):
        for n in [1, 2, 3, 16, 27, 256]:
            hi, lo, _ = c.intervals(n, 'cpu')
            for block, (u, l) in enumerate(zip(hi.tolist(), lo.tolist())):
                covered = sorted(x for i, j in zip(l, u) for x in range(i, j))
                self.assertEqual(covered, list(range(block-1)))

    def test_group_change(self):
        model = c.Reader('Cross')
        self.assertEqual(model.order[::64].tolist(), [0, 128, 64, 192])
        z = torch.randn(2, 4, 256)
        for arm in c.ARMS:
            m = c.Reader(arm)
            self.assertTrue(torch.equal(z, c.regroup(c.regroup(z, m.order), m.inv)))

    def test_erasure(self):
        a, b = c.Reader('Cross'), c.Reader('Local')
        b.load_state_dict(a.state_dict())
        x = torch.randint(256, (1, 1024))
        with torch.no_grad():
            torch.testing.assert_close(a(x, erase=True), b(x))
            y = x.clone()
            y[:, :128] = 0
            self.assertTrue(torch.equal(b(y)[:, -1], b(x)[:, -1]))
            self.assertGreater(float((a(y)[:, -1]-a(x)[:, -1]).abs().max()), 0)
