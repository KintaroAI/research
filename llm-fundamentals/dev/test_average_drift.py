import unittest

import average_drift as d


class Drift(unittest.TestCase):
    def test_head_start(self):
        delta=d.difference(dict(fast=2.,slow=1.8),dict(fast=2.1,slow=1.9))
        self.assertAlmostEqual(delta['before'],.2)
        self.assertAlmostEqual(delta['resistance'],0.)
        self.assertAlmostEqual(delta['lead'],.2)

    def test_reversal(self):
        delta=d.difference(dict(fast=1.8,slow=2.),dict(fast=2.3,slow=2.05))
        self.assertAlmostEqual(delta['lead'],.25)
        self.assertAlmostEqual(delta['resistance'],.45)

    def test_old_only(self):
        arms={}
        for key in ('SG','GS'):
            scores={}
            for tick,v in [('0',0.),('80',.02),('128',.05)]:
                scores[tick]={tag+'-'+k:dict(fast=1+5*v,slow=1+(v if k==key[0] else 10*v))
                              for tag in ('old','end') for k in key}
            arms[key]=dict(delay=80,scores=scores)
        alarm=d.verdict(arms,'alarm')
        self.assertEqual(alarm['stable'],dict(fast=False,slow=True))
        self.assertTrue(alarm['resistant'])
        self.assertFalse(d.verdict(arms,'extended')['stable']['slow'])
        arms['SG']['scores']['80']['end-S']['slow']=1.1
        self.assertFalse(d.verdict(arms,'alarm')['resistant'])
