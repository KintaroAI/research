import math
import unittest
import numpy as np
import cold_start as run


class Checks(unittest.TestCase):
    def test_alarm(self):
        for step in (132,6144,None,6145,6176):
            result = run.detect(dict(step=step) if step else None)
            valid = step in (6145,6176)
            self.assertEqual(result['autonomous'],valid)
            self.assertEqual(result['delay'],step-6144 if valid else 0)

    def test_diagnostic(self):
        measure = dict(damage=dict(s=.03),acquisition=dict(g=.1),novel_cost=dict(g=-.09))
        arms = dict(fixed=dict(end=8192,returns=dict(routed=2.02,live=2.05)),
                    winner=dict(end=8192,tests={'6144':measure,'8192':measure},returns=dict(routed=2.)))
        for good in (True,False):
            verdict = run.decision(dict(autonomous=good),arms)
            self.assertEqual(verdict['passed'],good)
            self.assertTrue(verdict['qualified'])
            self.assertFalse(verdict['paired_margin'])
        measure['damage']['s']=.03001
        self.assertFalse(run.decision(dict(autonomous=True),arms)['passed'])
        arms['winner']['end']=512
        self.assertTrue(run.decision(dict(autonomous=True),arms)['stopped'])

    def test_early_gate(self):
        probes = {'old-G':dict(live=4.3),'end-G':dict(live=math.log2(27)),'old-S':dict(live=5.9)}
        self.assertFalse(run.no_skill(512,probes,'G'))
        self.assertTrue(run.no_skill(2048,probes,'G'))
        self.assertTrue(run.no_skill(512,probes,'S'))

    def test_order(self):
        for key in ('SG','GS'):
            visits = list(run.pattern(key))
            self.assertEqual(len(set(visits)), 2048)
            for k in key:
                self.assertEqual([j for s,j in visits if s==k], list(range(1024)))
            self.assertEqual(''.join(s for s,_ in visits),(key[0]*64+key[1]*64)*16)
            data = {k:[(k,i) for i in range(6144)] for k in key}
            fresh = {k:[(k,i+6144) for i in range(1024)] for k in key}
            seq = list(run.sequence(key,data,fresh))
            self.assertEqual(len(set(seq)),8192)
            self.assertEqual(seq[6144],(key[0],6144))
            self.assertEqual(seq[-1],(key[1],7167))

    def test_alignment(self):
        for lag in (0, 1, 7, 32):
            pref = np.zeros(6144-lag,dtype=int)
            choice = np.r_[pref,np.tile(np.repeat([1,0],64),16)]
            costs = np.r_[pref,np.arange(2048)]
            log = dict(choice=choice,best=choice,live=costs,saved=costs,routed=costs)
            sums = run.summarize(log,'SG',lag)
            self.assertEqual(sums['second']['saved_updates'],0)
            self.assertEqual(sums['returns']['saved_updates'],1024)
            self.assertEqual(sums['visits'][0]['routed'],31.5)
            self.assertEqual(sums['visits'][-1]['routed'],2015.5)
            self.assertEqual(sums['scores']['choice']['wrong'],0)
            self.assertEqual(sums['scores']['choice']['at_boundary'],31)
