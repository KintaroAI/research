"""CPU checks on schedule, scoring, stale graphs and paired timing decisions."""
from collections import Counter
import itertools
import unittest

import numpy as np
import torch

import search_speed as s


class SpeedTest(unittest.TestCase):
    def test_order(self):
        for length in s.LENGTHS:
            order = list(s.schedule(length))
            self.assertEqual(len(order),s.ROUNDS)
            for idx in range(0,len(order),4):
                group = order[idx:idx+4]
                for col in zip(*group,strict=True):
                    self.assertCountEqual(col,s.ARMS)
                pairs = Counter(x for r in group for x in itertools.pairwise(r))
                self.assertEqual(pairs,Counter(itertools.permutations(s.ARMS,2)))

    def test_prompts(self):
        raw = np.random.default_rng(181).integers(256,size=224*s.T,dtype=np.uint8)
        for length in s.LENGTHS:
            parts = s.prompts(raw,length)
            self.assertEqual(parts.shape,(36,length))
            np.testing.assert_array_equal(parts.ravel(),raw[80*s.T:80*s.T+36*length])
        raw.fill(0)
        with self.assertRaises(AssertionError):
            s.prompts(raw,s.T)

    def test_edit(self):
        from unittest.mock import patch
        def f(x):
            return x.float().cumsum(0).reshape(-1,1)
        a = torch.arange(128,dtype=torch.uint8)
        with patch.object(s,'predict',lambda m,x,k:f(x)):
            rec, logits = s.compare(f,None,None,a)
            torch.testing.assert_close(f(a),logits)
            self.assertEqual(rec['prefix'],0)
            with self.assertRaises(AssertionError):
                s.compare(lambda x:f(a),None,None,a)
            with self.assertRaises(AssertionError):
                s.compare(lambda x:f(x).flip(0),None,None,a)

    def test_paired(self):
        mem = {k:dict(pool_bytes=2,eager_bytes=1) for k in s.ARMS}
        def data(i, arm):
            v = 1.
            if arm == 'Tree32' and i < 9:
                v = .5
            if arm == 'Time32' and i < 10:
                v = .8
            return dict(wall_ms=v,event_ms=.9*v)
        length = max(s.LENGTHS)
        trials = [dict(order=o,times={k:data(i,k) for k in o})
                  for i,o in enumerate(s.schedule(length))]
        costs = {str(length):s.analyze(length,dict(memory=mem,rounds=trials))}
        scores = {k:dict(bpb=.75) for k in s.ARMS}
        status, results = s.decision(costs,scores)
        self.assertEqual(status,'success')
        self.assertFalse(results['Tree32']['faster'])
        scores['Time32']['bpb'] = .82
        self.assertEqual(s.decision(costs,scores)[0],'inconclusive')
        costs[str(length)]['Time32']['wall_ms']['faster'] = 9
        self.assertEqual(s.decision(costs,scores)[0],'negative')
        trials[0]['times']['Full']['wall_ms'] = 0.
        with self.assertRaises(AssertionError):
            s.analyze(length,dict(memory=mem,rounds=trials))


if __name__=='__main__':
    unittest.main()
