"""F599. Exact routes, causal changes and a differentiable disposable test."""
import unittest
import torch

from memory_boxes import PEOPLE
from memory_day_scores import fixtures,delta
from memory_days import calendars
from memory_route import fixed,features,follow,fit
import numpy as np


class TestLookup(unittest.TestCase):
    def test_fixed(self):
        x = ["white","ball","red","key"]
        self.assertEqual(fixed("key",x,["red","Sam","white","Ann"]),"Sam")
        self.assertIsNone(fixed("key",x,["red","Sam","red","Ann"]))
        self.assertIsNone(fixed("cup",x,["red","Sam","white","Ann"]))

    def test_marginal(self):
        z = torch.eye(6)
        a = z[[0,2,1,3]][None].repeat(2,1,1)
        b = z[[1,4,0,5]][None].repeat(2,1,1)
        hops = features(a,b,z[[2,3]])
        w = torch.tensor([0.,20.,20.,0.,0.,0.])
        q,p = follow(hops,w)
        self.assertEqual(q.argmax(1).tolist(),[1,0])
        self.assertEqual(p.argmax(1).tolist(),[0,1])
        self.assertTrue(torch.allclose(q.sum(1),torch.ones(2)))
        self.assertTrue(torch.equal(follow(hops,torch.zeros(6))[0],torch.full((2,2),.5)))

    def test_versions(self):
        vocab = {}
        rows = []
        for i in range(4):
            first = dict(teacher=PEOPLE[1],oracle=PEOPLE[0])
            rows.append(dict(names=PEOPLE[:2],first=first,refs={"peak":12},cutoff=15,left="x",gold=0))
        events,cases,_ = calendars(rows,lambda k:vocab.setdefault(k,len(vocab)),False,True)
        self.assertEqual(len(events),20)
        for i in range(4):
            c,d,e,f = cases[4*i:4*i+4]
            self.assertEqual(c["gold"],f["gold"])
            self.assertNotEqual(c["gold"],d["gold"])
            self.assertNotEqual(c["gold"],e["gold"])
            self.assertEqual(c["refs"]["teacher"],e["refs"]["stale"])
            self.assertNotEqual(e["refs"]["teacher"],e["refs"]["stale"])
            self.assertNotEqual(e["truth"],e["refs"]["teacher"])

    def test_metrics(self):
        self.assertEqual(fixtures(),5)
        self.assertEqual(delta(np.ones(10),np.zeros(10)),[1,1,1])


if __name__=="__main__":
    unittest.main()
