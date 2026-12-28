"""C109 tests on synthetic layouts outside the registered walks."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

import check_recombine_detectors as audit
import recombine_detectors as c


def synthetic():
    pairs = [[i,(i+1)%8] for i in range(8)]
    routes = [[i,(i+2)%8] for i in range(8)]
    hidden = ['0001']*8
    frozen = ['0110']+['0001','1110']*3+['1110']
    original = dict(wires=dict(pairs=pairs,routes=routes,quartets=[pairs[a]+pairs[b] for a,b in routes]),
        secret=dict(lower=hidden,gates=['0001']*8),stats=dict(Last=dict(
            senders=[dict(table=f,right=int(i!=0)) for i,f in enumerate(frozen)],
            readers=[dict(table='0000',functional=0,errors=0) for i in range(8)])))
    stream = [f'{i:024b}' for i in range(2048)]
    return original,stream


class TestRecombine(unittest.TestCase):
    def test_practice_starts_empty_and_updates_correctly(self):
        q = np.tile(np.arange(16),4)
        y = np.repeat(np.array([(v==0) for v in q],dtype=np.uint8)[:,None],8,axis=1)
        states,log = c.train('Direct',c.stream(q,y),[])
        self.assertEqual(set(log['guesses'][0][:2]),{'0','1'})
        self.assertEqual(log['reports'][0][:3],'001')
        self.assertEqual(states[-1][0][0],32768)
        self.assertEqual(states[0][0][0],32768)

    def test_one_report_only(self):
        z = np.zeros(8,dtype=np.uint8)
        trial = c.feedback(1,z)
        _,reply = next(trial)
        self.assertTrue(np.all(reply(z)))
        with self.assertRaises(AssertionError):
            reply(z)
        trial = c.feedback(1,z)
        next(trial)
        with self.assertRaises(AssertionError):
            next(trial)

    def test_gate_and_raw_maps(self):
        for x,g in product(range(4),range(8)):
            self.assertEqual(c.GATES[x,g],int(audit.GATES[g][x]))
        for a,b,u,v,k in product(range(4),range(4),range(4),range(4),range(8)):
            expected = audit.GATES[k][2*(a==u)+(b==v)]
            self.assertEqual(c.COMPOSE[4*a+b,32*u+8*v+k],int(expected))

    def test_equivalent_quartet_partitions(self):
        # All four raw bits must equal one. Any pairing gives the same output.
        table = np.stack([c.predictions('Quartet',u) for u in range(16)])
        truth = np.eye(16,dtype=np.uint8)[15]
        hits = np.flatnonzero(np.all(table==truth[:,None],axis=0))
        self.assertEqual({h//128 for h in hits},{0,1,2})
        self.assertEqual(len(hits),3)
        damaged = table.copy()
        damaged[4,hits[1]] ^= 1
        self.assertFalse(np.all(damaged[:,hits[1]]==truth))

    def test_unknown_wires_and_reversals(self):
        q = np.zeros((64,8),dtype=np.uint8)
        y = np.ones((64,8),dtype=np.uint8)
        normal,log = c.train('Search',c.stream(q,y),list(range(224)))
        backward,_ = c.train('Search',c.stream(q,y),list(reversed(range(224))))
        for a,b in zip(normal,backward):
            self.assertEqual(a[0][:2],b[0][:2][::-1])
            self.assertEqual(a[0][2:], [112,0])
        self.assertEqual(log['guesses'][0],'1'*64)

    def test_generated_stream_has_no_old_inputs(self):
        old,stream = synthetic()
        used = set(stream)
        pairs = c.eligible(old['wires'])
        self.assertEqual(len(pairs),12)
        for p in pairs:
            case,rows,orders = c.task('synth',p,old['wires'],used)
            self.assertTrue(set(rows).isdisjoint(stream))
            self.assertEqual(sorted(case['order']),list(range(256)))
            self.assertEqual(sorted(orders['Told']),list(range(8)))
            self.assertEqual(orders['Search'],orders['Shuffled'])
        self.assertEqual(len(used),2048+12*256)


class TestSyntheticLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original,cls.stream = synthetic()
        cls.key,cls.row,cls.records,_ = c.run_layout(('synth',cls.original,cls.stream))

    def test_replay(self):
        self.assertEqual(self.row['before'],self.row['after'])
        self.assertEqual(audit.verify_layout((self.key,self.row,self.records,self.original,self.stream)),self.key)

    def test_tamper(self):
        for what in ('errors','priority','reports','active','route','reverse'):
            case = deepcopy(self.row['cases'][0])
            record = deepcopy(self.records[0])
            if what in ('priority','reports'):
                record['logs']['Search'][what]='bad'
            else:
                case['results']['Search'][3][0][c.FIELDS.index(what)]+=1
            with self.assertRaises(AssertionError):
                audit.verify_case(self.key,self.row,case,record,list(range(8)),[False]+[True]*7,set(self.stream))

    def test_generalization_and_disambiguation(self):
        for case in self.row['cases']:
            damage = 0 in case['pair']
            self.assertEqual(case['correct'],1 if damage else 2)
            for m in c.ARMS:
                for t,stage in zip(c.TIMES,case['results'][m],strict=True):
                    for vector in stage:
                        q = dict(zip(c.FIELDS,vector,strict=True))
                        self.assertEqual(q['whole'],q['loss']+q['errors'])
                        if m in ('Told','Search'):
                            self.assertEqual(q['possible'],int(not damage))
                        if m=='Direct':
                            self.assertEqual(q['errors'],q['novel_errors'])
                        if m in ('Scratch','Quartet'):
                            self.assertTrue(q['possible'])
                        if m=='Told':
                            self.assertEqual(q['route'],1)
                            self.assertEqual(q['outside'],0)
                        if m=='Search' and q['whole']==0:
                            self.assertEqual(q['missed']+q['excess'],0)
                            self.assertEqual(q['route'],1)

    def test_comparison_requires_strict_gains(self):
        row=dict(Search={'32':dict(exact=50,errors=10)},Direct={'32':dict(exact=49,errors=11)})
        self.assertTrue(c.compare([row,row],'Direct','32')['stable'])
        self.assertFalse(c.compare([row],'Direct','32')['stable'])
        row['Direct']['32']['exact']=50
        self.assertFalse(c.compare([row,row],'Direct','32')['win'])


if __name__=='__main__':
    unittest.main()
