import unittest

import numpy as np
import torch

import audit272
from subword_categorical import Categorical,objective,packet


class Tests(unittest.TestCase):
    def test_wire(self):
        x = np.arange(4096,dtype='i8').reshape(-1,2,4)
        np.testing.assert_array_equal(x,audit272.inverse(packet(torch.tensor(x))))

    def test_choose(self):
        m = Categorical()
        v = torch.nn.functional.normalize(torch.randn(3,2,256),dim=-1)
        ids,q,_ = m.choose(v)
        old,lookup,_ = m.quantize(v)
        self.assertTrue(torch.equal(ids,old) and torch.equal(q,lookup))

    def test_update(self):
        m = Categorical()
        ids = torch.arange(128).reshape(2,64)
        loss,*_ = objective(m,ids)
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and m.levels.grad.norm(dim=1).min()>0)
        self.assertTrue(m.queries.grad.norm(dim=1).min()>0)

    def test_damage(self):
        v = np.arange(256).reshape(-1,2,4)
        table = np.ones((4096,4,64))/8
        self.assertEqual(audit272.compare(v,v,table)['both'],1.)
        self.assertEqual(audit272.compare(v[::-1],v,table)['symbol'],0.)

    def test_decision(self):
        entries = [dict(acc=.87,donor=.01,copy=.50,default=.5,top=.01,
                        expand={str(d-1):dict(symbol=.41,mode=.35)}) for d in range(4)]
        self.assertEqual(audit272.decision(entries),'success')
        entries[2]['expand']['1']['mode'] = .4
        self.assertEqual(audit272.decision(entries),'negative')


if __name__=='__main__':
    unittest.main()
