"""Check the single-query execution against distinct full CPU Transformer modules."""
import unittest

import torch
from torch.nn import functional as F

import private_decoder as decoder
from check_private_transformers import Triangular


def state(bank):
    return bank.weights, bank.m, bank.v, bank.steps


class TinyTransformers(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        self.rng = torch.Generator().manual_seed(20261227)

    def test_same_start_separate_storage(self):
        initial = torch.random.get_rng_state()
        small = decoder.Bank(2,device='cpu')
        large = decoder.Bank(200,device='cpu')
        self.assertTrue(torch.equal(initial,torch.random.get_rng_state()))
        self.assertEqual(large.weights.shape,(200,3935))
        self.assertTrue(torch.equal(large.weights, small.weights[0].expand_as(large.weights)))
        large.weights[19,2] = 99
        self.assertTrue(torch.equal(small.weights[0], large.weights[20]))
        self.assertTrue(all(x.count_nonzero()==0 for x in state(large)[1:]))

    def test_triangular(self):
        model = Triangular(decoder.initial())
        x = torch.randint(27,(2,8),generator=self.rng)
        x[1,:5] = x[0,:5]
        z = model(x)
        torch.testing.assert_close(z[0,:5],z[1,:5],rtol=0,atol=0)
        self.assertFalse(torch.equal(z[0,5:],z[1,5:]))
        for pos in range(8):
            tokens = x[0:1].expand(2,-1).clone()
            tokens[1,pos] = (tokens[1,pos]+1)%27
            logits = model(tokens)
            self.assertFalse(torch.equal(logits[0,-1],logits[1,-1]))
            torch.testing.assert_close(logits[0,:pos],logits[1,:pos],rtol=0,atol=0)

    def test_all_parameter_gradients(self):
        rows = decoder.initial().repeat(3,1).requires_grad_(True)
        x = torch.randint(27,(11,8),generator=self.rng)
        x[0] = 0
        labels = torch.randint(27,(11,),generator=self.rng)
        ids = torch.arange(11)%3
        z = decoder.forward(rows.index_select(0,ids),x)
        loss = F.cross_entropy(z,labels,reduction='none')
        (loss / torch.bincount(ids)[ids]).sum().backward()
        for i in range(3):
            model = Triangular(rows[i])
            logits = model(x[ids==i])[:,-1]
            torch.testing.assert_close(logits,z[ids==i],atol=2e-6,rtol=2e-6)
            F.cross_entropy(logits,labels[ids==i]).backward()
            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            torch.testing.assert_close(rows.grad[i],grad,atol=3e-7,rtol=3e-5)

    def test_private_adam(self):
        # The gradient of a uniform key bias is exactly zero in real arithmetic.
        # Compare full-module optimization in float64 to avoid magnifying the
        # roundoff of that cancellation through Adam's 1e-8 denominator.
        bank = decoder.Bank(6,device='cpu')
        bank.weights, bank.m, bank.v = (x.double() for x in state(bank)[:3])
        models = [Triangular(w) for w in bank.weights]
        optim = [torch.optim.Adam(m.parameters(),lr=.003,betas=(.9,.99),eps=1e-8,foreach=False)
                 for m in models]
        for labels in ([3,0,3,3,2,0],[3,3,2],[3],[5,0,5,3,3,1,5]):
            ids = torch.tensor(labels)
            x = torch.randint(27,(len(ids),8),generator=self.rng)
            x[0] = 26
            y = torch.randint(27,(len(ids),),generator=self.rng)
            saved = [t.clone() for t in state(bank)]
            z = bank.logits(x,ids)
            self.assertFalse(z.requires_grad)
            self.assertTrue(all(torch.equal(t,u) for t,u in zip(state(bank),saved)))
            pre = bank.step(x,y,ids)
            self.assertFalse(pre.requires_grad)
            torch.testing.assert_close(pre,F.cross_entropy(z,y,reduction='none'),rtol=0,atol=0)
            for i, (model,opt) in enumerate(zip(models,optim)):
                use = ids == i
                if not use.any():
                    self.assertTrue(all(torch.equal(t[i],u[i]) for t,u in zip(state(bank),saved)))
                    continue
                opt.zero_grad(set_to_none=True)
                scores = model(x[use])[:,-1]
                torch.testing.assert_close(z[use],scores,atol=2e-7,rtol=2e-7)
                F.cross_entropy(scores,y[use]).backward()
                opt.step()
                for actual, name in ((bank.weights,None),(bank.m,'exp_avg'),(bank.v,'exp_avg_sq')):
                    vectors = [p.detach() if name is None else opt.state[p][name] for p in model.parameters()]
                    expected = torch.cat([v.flatten() for v in vectors])
                    torch.testing.assert_close(actual[i],expected,rtol=1e-6,atol=1e-7)
                self.assertTrue(all(int(opt.state[p]['step']) == int(bank.steps[i])
                                    for p in model.parameters()))
        self.assertEqual(bank.steps.tolist(),[2,1,2,4,0,1])

    def test_float32_optimizer_only(self):
        bank = decoder.Bank(4,device='cpu')
        params = [torch.nn.Parameter(w.clone()) for w in bank.weights]
        opts = [torch.optim.Adam([p],lr=.003,betas=(.9,.99),eps=1e-8,foreach=False) for p in params]
        for chosen in ([1,2], [2,3], [1,2,3]):
            ids = torch.tensor(chosen)
            grads = torch.randn((len(ids),3935),generator=self.rng)
            bank._adam(ids,bank.weights.index_select(0,ids),grads)
            for i,g in zip(chosen,grads):
                params[i].grad = g
                opts[i].step()
            for i,p in enumerate(params):
                torch.testing.assert_close(bank.weights[i],p,atol=2e-7,rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
