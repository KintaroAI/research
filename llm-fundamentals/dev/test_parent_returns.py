import unittest

import numpy as np
import torch

import parent_returns as p


class Return(unittest.TestCase):
    def test_ties(self):
        for mode in p.MODES:
            self.assertEqual(p.choose([3,2,2],1,mode),(2,2))
            self.assertEqual(p.choose([2,2,2],0,mode),(2,2))
        self.assertEqual(p.choose([1,1,2],0,'redirect'),(0,1))
        self.assertEqual(p.choose([1,1,2],0,'skip'),(0,-1))

    def test_only_when_parent_wins(self):
        for mode in p.MODES:
            self.assertEqual(p.choose([2,1,3],0,mode),(1,1))
        self.assertEqual(p.choose([2,1,3],1,'live'),(1,1))
        self.assertEqual(p.choose([2,1,3],1,'redirect'),(1,0))
        self.assertEqual(p.choose([2,1,3],1,'skip'),(1,-1))

    def test_schedule(self):
        g=torch.arange(512)[:,None].expand(512,129)
        rows=p.mix(g,1000+g)
        self.assertEqual(rows[63,0],63)
        self.assertEqual(rows[64,0],1000)
        self.assertEqual(rows[128,0],64)
        self.assertEqual(rows[-1,0],1511)

    def test_carry(self):
        loss=np.random.default_rng(10).uniform(.1,8,(281,3))
        whole,priors=p.fork.three(loss,[1/3]*3)
        _,first=p.fork.three(np.vstack((loss[:256],[0,0,0])),[1/3]*3)
        scores,second=p.fork.three(loss[256:],first[-1])
        np.testing.assert_array_equal(second,priors[256:])
        np.testing.assert_array_equal(scores,whole[256:])

    def test_savings(self):
        stop=lambda m:dict(end=m,at={str(n):dict(scores=dict(overall=.5,G=.2,X=.8,updates=n),worst=.02)
                                     for n in (128,1024) if n<=m})
        results={k:stop(1024) for k in p.MODES}
        for k in ('redirect','skip'):
            results[k]['at']['1024']['scores']['overall']=.52
        self.assertTrue(p.compare(results)['passed'])
        results['skip']=stop(128)
        self.assertEqual(p.compare(results)['common'],128)
        self.assertFalse(p.compare(results)['passed'])
