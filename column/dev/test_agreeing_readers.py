"""C87 tests of skipped steps, timing, matched supervision and fresh-layout gates."""
from copy import deepcopy
from random import Random
import unittest

import agreeing_readers as p
import check_agreeing_readers as audit
from test_relative_messages import synthetic


class Agreement(unittest.TestCase):
    def test_withholding_advances_time_and_preserves_ranking(self):
        a,b = [0]*24,[0]*24
        b[0] = 1
        q = p.c85.TransitionNode([0,1,2,3],a)
        q.predict(b)
        p.learn(q,b,1,False)
        self.assertEqual(q.previous,b)
        self.assertEqual(q.counts,b)
        self.assertTrue(all(d.seen==0 and d.cover==0 for d in q.bank.cells.values()))
        q.predict(a)
        p.learn(q,a,1,True)
        d = q.bank.cells[p.base.INDEX[(0,1)]]
        self.assertEqual(d.cover,5)
        self.assertEqual(d.seen,1)
        self.assertEqual(q.counts[0],2)
        self.assertIsNone(q.bank.pending)

    def test_shuffled_exact_per_block(self):
        rng = Random(8)
        rows = ['1'*8]+[p.base.bits([rng.randrange(2) for j in p.N]) for i in range(1023)]
        mask = p.shuffle(454,1,rows)
        self.assertNotEqual(rows,mask)
        self.assertEqual(mask[0],rows[0])
        for j in p.N:
            for t in range(0,1024,128):
                self.assertEqual(sum(int(b[j]) for b in rows[t:t+128]),sum(int(b[j]) for b in mask[t:t+128]))

    def test_all_replay_clean_and_ambiguous(self):
        spec,rows = synthetic()
        args = spec['initial'],spec['top'],spec['mapping']
        for k in (1,4):
            practice = deepcopy(rows[:1024])
            if k==4:
                rng = Random(22)
                for i in range(1,1024):
                    x = practice[i-1][0].copy()
                    for idx in rng.sample(range(24),k):
                        x[idx] ^= 1
                    y = [x[j]^x[(j+1)%8]^spec['signs'][j] for j in p.N]
                    practice[i] = (x,practice[i][1],y,p.old.relations(y,2))
            ref,_ = p.c85.train(*args,p.c81.live(practice,False),True)
            p.c85.evaluate(ref,spec,practice,rows[1024:],'Transitions')
            records = {}
            masks = audit.schedule('83',str(k),practice)
            for arm in p.ARMS:
                restricted = [(x,h,None,z) for x,h,y,z in practice]
                stream = p.c81.live(restricted,False)
                mask = p.shuffle(83,k,records['Agree']['accepted']) if arm=='Shuffled' else None
                records[arm],_ = p.train(*args,stream,arm,mask)
            self.assertEqual(records['Agree']['costs']['extra_previous'],records['Shuffled']['costs']['extra_previous'])
            self.assertLess(records['Agree']['costs']['extra_previous'],16384)
            for arm in p.ARMS:
                rec = records[arm]
                score = p.evaluate(records,spec,practice,rows[1024:],arm)
                if arm=='All':
                    self.assertEqual({n:v for n,v in rec.items() if n!='accepted'},ref)
                def verify(r):
                    return audit.inspect(arm,r,practice,rows[1024:],spec['top'],spec['mapping'],spec['initial'],
                                         spec['layout'],spec['signs'],spec['components'],masks)
                self.assertEqual(verify(rec),score)
                if arm=='Agree':
                    self.assertEqual(sum(c['withheld'][1]+c['withheld'][3] for c in score['cells']),0)
                    self.assertEqual(sum(c['withheld'][2] for c in score['cells'])==0,k==1)
                    tampered = deepcopy(rec)
                    tampered['accepted'][10] = ''.join(str(1-int(z)) for z in rec['accepted'][10])
                    with self.assertRaises(AssertionError):
                        verify(tampered)

    def test_robust_gates(self):
        def outcome(n):
            return dict(blocks=[0]*7+[n],frozen=dict(test=n,exact=8,paths=[True]*8,lower=0,
                         swaps=dict(conflicts=2048,joint=2048,noise_flips=0)))
        layouts = {s:dict(stats={k:{n:outcome(int(n!='Agree')) for n in audit.ARMS} for k in audit.COUNTS})
                   for s in audit.SEEDS}
        def verdict():
            q = p.judge(layouts)
            self.assertEqual(q,audit.report(layouts))
            return q['4']
        self.assertTrue(verdict()['timing'] and verdict()['live'])
        layouts['8401']['stats']['4']['Agree'] = outcome(1)
        self.assertTrue(verdict()['timing'])
        layouts['8702']['stats']['4']['Shuffled'] = outcome(0)
        self.assertFalse(verdict()['timing'])
        self.assertTrue(verdict()['comparisons']['All']['frozen'])
        self.assertFalse(verdict()['comparisons']['Shuffled']['frozen'])


if __name__=='__main__':
    unittest.main()
