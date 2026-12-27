import unittest
import torch
import long_absence as run


class Check(unittest.TestCase):
    def test_order(self):
        for k,i in [('SG',1),('GS',0)]:
            order=run.novel_order(786433,k)
            baseline=run.te.starts(786433,2048,run.te.SEED+i)
            self.assertTrue(torch.equal(order,baseline.flatten()[:6144]))
            self.assertEqual(len(set(order.tolist())),6144)

    def test_extend(self):
        for key in ('SG','GS'):
            rows=list(run.extend(key))
            self.assertEqual([(s,j) for s,j,added in rows if not added],list(run.rc.stream(key)))
            self.assertEqual(len(set(rows)),run.FINAL)
            self.assertEqual(''.join(s for s,j,extra in rows),key[1]*6656+(key[0]*64+key[1]*64)*4)
            self.assertEqual(sum(extra for s,j,extra in rows),6144)

    def test_measures(self):
        def scores(s,g):
            return {'old-S':{'routed':s},'old-G':{'routed':g}}
        row=run.costs(scores(2.,1.5),scores(1.8,2.8),scores(1.7,1.9),scores(1.85,1.49),'SG')
        self.assertAlmostEqual(row['acquisition']['old-G'],.4)
        self.assertAlmostEqual(row['damage']['old-S'],.2)
        self.assertTrue(run.abort('winner',row))
        self.assertFalse(run.abort('fixed',row))

    def test_limits(self):
        measure={'damage':{'a':.01},'acquisition':{'b':.11},'novel_cost':{'c':.02}}
        arms=dict(fixed=dict(end=7168,returns=dict(routed=2.,live=2.04)),
                  winner=dict(end=7168,tests={'6656':measure,'7168':measure},returns=dict(routed=2.)))
        self.assertTrue(run.decision(arms)['passed'])
        self.assertFalse(run.decision(arms)['old_margin_met'])
        measure['acquisition']['b']=.09999
        self.assertFalse(run.decision(arms)['passed'])
        del arms['winner']
        self.assertTrue(run.decision(arms)['stopped'])
