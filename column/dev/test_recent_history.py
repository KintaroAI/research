"""C112 tests on invented examples and development layout 16."""
from copy import deepcopy
import unittest

import numpy as np

import check_recent_history as audit
import recent_history as c


class Buffer(unittest.TestCase):
    def test_eviction(self):
        rows = [1,7,5,2,9]
        y = [0,1,0,1,1]
        for size in range(7):
            for style in c.BUFFERS:
                kept = c.keep(rows,y,size,style)
                wanted = list(zip(rows,y))
                self.assertEqual(kept,[] if not size else wanted[:size] if style=='First' else wanted[-size:])
                self.assertLessEqual(len(kept),size)

    def test_no_access(self):
        class Bank:
            def __getitem__(self,row):
                if row!=7:
                    raise RuntimeError('Discarded observation read')
                return np.array([0,1])
        self.assertEqual(c.counter([],Bank(),2).tolist(),[0,0])
        self.assertEqual(c.counter([(7,1)],Bank(),2).tolist(),[1,0])

    def test_threshold_includes_larger_capacities(self):
        status = dict(refs=dict(full=dict(exact=10,errors=5),stay=dict(exact=0,errors=55)),
                      curves={k:[[10,5,0,0,10,0,0,0] for _ in range(37)] for k in c.ARMS})
        status['curves']['FixedFirst'][9][0]=8
        status['curves']['FixedFirst'][10]=[9,10,0,0,9,1,0,0]
        status['curves']['AdaptiveRecent'][36][1]=11
        result = c.thresholds([status])
        self.assertEqual(result['FixedFirst'],[10,11])
        self.assertEqual(result['AdaptiveRecent'],[None,None])
        self.assertEqual(result,audit.limits([status]))

    def test_fixed_commits(self):
        indicators=np.zeros((32,2),dtype=np.uint8)
        indicators[4,1]=1
        log=[]
        def respond(j,v):
            log.append((j,v))
            return int(v==indicators[j,1])
        got=c.learn(np.zeros(2,dtype=np.uint8),indicators,np.ones(32,dtype=bool),
                    [np.arange(32)]*2,iter([3,4]),respond,np.arange(2))
        self.assertEqual(log,[(3,0),(4,0)])
        self.assertEqual(got,(1,1,[3,4],'00','10'))
        with self.assertRaises(AssertionError):
            c.learn(np.zeros(2,dtype=np.uint8),indicators,np.ones(32,dtype=bool),
                    [np.arange(32)]*2,iter([4,4]),respond,np.arange(2))


def demo():
    seed,old,log,_=c.old.run(('16',None))
    cases={}
    for case,data in zip(old['cases'],log['cases'],strict=True):
        for g,t in enumerate(case['trials']):
            if t['switch'] in (0,3) and t['switch'] not in cases:
                job=(seed,old,case,data,g,t)
                cases[t['switch']] = (*job,*c.decision(*job)[:2])
    return cases


class Simulated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = demo()

    def test_restore(self):
        self.assertEqual(set(self.events),{0,3})
        for job in self.events.values():
            self.assertEqual(audit.check_task(job),'16')

    def test_boundaries(self):
        for t,job in self.events.items():
            row=job[-2]
            for arm,values in row['curves'].items():
                self.assertEqual(values[32+t:], [values[-1]]*(5-t))
                self.assertEqual(len(values[-1][6]),4-t)
                if 'Adaptive' not in arm:
                    self.assertTrue(all(v[6]==values[0][6] for v in values))
                    self.assertTrue(all(v[1]>=w[1] for v,w in zip(values,values[1:])))

    def test_reject_changed_history(self):
        job=self.events[0]
        for i in [0,1,2,3,4,5,6,7,8]:
            row=deepcopy(job[-2])
            values=row['curves']['FixedRecent'][0]
            values[i]=99 if i<6 else 'changed'
            with self.assertRaises(AssertionError):
                audit.check_task((*job[:-2],row,job[-1]))


if __name__=='__main__':
    unittest.main()
