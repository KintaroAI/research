"""C81 checks with a synthetic learned stack and a known wake."""
import copy
from random import Random
import unittest

import reader_feedback as p
import check_reader_feedback as audit


def fixture():
    rng = Random(105)
    mapping = rng.sample(range(24),24)
    fixed = [[3,9,12,16] for _ in p.N]
    item = dict(initial=fixed,mapping=mapping)
    layers = []
    for order,stride in ((list(range(8)),1),(mapping,2)):
        for j in p.N:
            pair = tuple(sorted([order[j],order[(j+stride)%8]]))
            layers.append([p.base.INDEX[pair],'0110',False,0])
    rows = []
    for t in range(1792):
        x = [0]*24 if t<2 else [rng.randrange(2) for _ in range(24)]
        if t==1:
            x[9] = 1
        lower = p.old.relations(x[:8],1)
        if t>0:
            lower[3] = x[3]^x[9]
        rows.append((x,[rng.randrange(2) for _ in range(16)],lower,p.old.relations(lower,2)))
    return layers,item,rows,dict(j=3,after=1,pair=[3,9])


class Feedback(unittest.TestCase):
    def test_routes_follow_the_learned_readers(self):
        states,item,_,_ = fixture()
        # Swap the identity of two readers and require both return wires to follow.
        states[8],states[13] = states[13],states[8]
        wired = p.routes(states[8:],item['mapping'])
        self.assertEqual(wired[0],[5,6])
        self.assertEqual(wired[5],[0,3])
        self.assertEqual(p.local_errors(wired,[0,0,0,0,0,1,1,0]),[1]+[0]*7)

    def test_equivalence_is_not_exact_repair(self):
        states,item,_,_ = fixture()
        rows = p.diagnose(states,item['mapping'])
        self.assertEqual(rows,audit.diagnostic(states[8:],item['mapping']))
        opposite = next(d for d in rows if d['errors']=='10001000')
        self.assertEqual(opposite['flags'],'10101010')
        self.assertFalse(opposite['restored'])
        invisible = next(d for d in rows if d['errors']=='10101010')
        self.assertEqual(invisible['misses'],'00000000')
        self.assertTrue(invisible['restored'])
        self.assertFalse(invisible['exact'])

    def test_correct_reports_without_lower_labels(self):
        states,item,rows,change = fixture()
        saved = {}
        class Forbidden:
            def __getitem__(self,index):
                raise AssertionError('Forbidden lower feedback')
        for arm in p.ARMS:
            direct = arm=='Direct'
            inputs = rows if direct else [(x,z,Forbidden(),upper) for x,z,_,upper in rows]
            rec,_ = p.train(arm,states,item['mapping'],item['initial'],p.live(inputs,direct))
            saved[arm] = rec
            measured,errors = p.assess(rec,rows,states,item['mapping'],change)
            checked,actual = audit.reconstruct(rec,arm,rows,change,item,states)
            self.assertEqual((measured,errors),(checked,(actual['live'],actual['test'])))
            self.assertEqual(measured['inference'],0)
            self.assertEqual(rec['costs']['direct'],1024*int(direct))
            self.assertEqual(measured['other_lower'],0)
            self.assertEqual(measured['delay'],None if arm=='Frozen' else 1)
        a,b,c = [saved[k]['logs'] for k in ('Readers','Direct','Lag')]
        self.assertEqual(a,b)
        self.assertEqual(a[3]['wake'],2)
        self.assertEqual(a[3]['targets'],[y[3] for _,_,y,_ in rows[2:1026]])
        self.assertEqual(c[3]['targets'],[y[3] for _,_,y,_ in rows[1:1025]])
        self.assertEqual(a[3]['blocks'][0]['state'][1],'0110')
        for field in ('flags','votes'):
            corrupt = copy.deepcopy(saved['Readers'])
            if field=='flags':
                corrupt['flags'][1] = '00000000'
            else:
                corrupt['logs'][3]['blocks'][0]['state'][1] = '1001'
            with self.assertRaises(AssertionError):
                audit.reconstruct(corrupt,'Readers',rows,change,item,states)

    def test_stationary_ignores_isolated_reader_failure(self):
        states,item,rows,_ = fixture()
        x,extra,lower,target = rows[0]
        target[2] ^= 1
        one = [(x,extra,lower,target)]*12
        rec,_ = p.train('Readers',states,item['mapping'],item['initial'],p.live(one,False))
        self.assertEqual(rec['costs']['updates'],0)
        self.assertEqual(rec['costs']['frozen'],192)
        self.assertEqual(rec['flags'],['0'*8]*12)

    def test_no_credit_for_missing_fresh_start(self):
        layouts = {str(n):dict(cases={}) for group in p.GROUPS.values() for n in group}
        self.assertEqual(p.decide(layouts),audit.decisions(layouts))
        self.assertEqual(p.decide(layouts)['fresh']['verdict'],'inconclusive')


if __name__=='__main__':
    unittest.main()
