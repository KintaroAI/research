import unittest

import torch

from subword_protected import Categorical, Protected, signature, objective


class ProtectionTests(unittest.TestCase):
    def test_same(self):
        m = Protected()
        x = torch.arange(128).reshape(2,64)
        with torch.no_grad():
            before = Categorical()
            before.load_state_dict(m.state_dict())
            y = objective(before,x)
            m.protect()
            z = objective(m,x)
            self.assertTrue(torch.equal(torch.stack(y),torch.stack(z)))
            self.assertIs(m.upper.table,m.base.table)

    def test_freeze(self):
        m = Protected().protect()
        x = torch.arange(128).reshape(2,64)
        before = signature(m)
        queries = m.queries.detach().clone()
        opt = torch.optim.AdamW(m.parameters(),lr=.0001)
        objective(m,x)[0].backward()
        self.assertTrue(all(p.grad is None for p in m.base.parameters()))
        self.assertTrue(m.levels.grad.norm(dim=1).min()>0)
        opt.step()
        self.assertEqual(before,signature(m))
        self.assertFalse(torch.equal(queries,m.queries))

    def test_damage(self):
        m = Protected().protect()
        before = signature(m)
        with torch.no_grad():
            m.upper.table.weight[12000,0] = 3
        self.assertNotEqual(before,signature(m))


if __name__=='__main__':
    unittest.main()
