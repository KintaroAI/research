"""C73 synthetic tests. A's counts and acceptance must survive the B intervention."""
import unittest

import borrowed_votes as b
import check_borrowed_votes as check
from test_reopen_links import examples


def broken(arm,rule='1001'):
    net = b.Receiver(arm)
    def teach(pair,table):
        idx = b.base.INDEX[pair]
        c = net.cells[idx]
        for k,n in enumerate((17,5,9,10)):
            for _ in range(n):
                c.teach(k,int(table[k]))
        net.keys[idx] = net.priority(c)
        net.lead = idx
    net.reopen([0,1,2,3])
    teach((0,1),'0110')
    net.step([0]*24,1,75,None,None)
    net.reopen([1,2,4,5])
    teach((1,2),rule)
    net.step([0]*24,1-int(rule[0]),175,None,None)
    return net


class Borrowed(unittest.TestCase):
    def test_independent_balance(self):
        signs = b.signs(123456)
        self.assertEqual(sorted(4*x+2*y+z for x,y,z in signs),list(range(8)))
        self.assertEqual(b.relabel([([1]*24,[0]*8)],signs,1)[0][1],[q[1] for q in signs])
        self.assertNotEqual(signs,b.signs(123457))

    def test_actual_sign_transfer_waits_for_identical_four_matches(self):
        nets = [broken(a) for a in ('Recall','Borrow','Addresses','Blind','Probe')]
        for t in range(176,180):
            entries = [n.step([0]*24,0,t,None,None) for n in nets]
            self.assertTrue(all(v==entries[0] for v in entries))
        for n in nets:
            self.assertTrue(n.log['accepted'])
            self.assertEqual(n.log['checks'],nets[0].log['checks'])
        ref,other = [n.log['restored'] for n in nets[:2]]
        self.assertEqual(ref['table'],'0110')
        self.assertEqual(other['table'],'1001')
        self.assertEqual(other['counts'],[list(reversed(q)) for q in ref['counts']])
        self.assertEqual([sum(q) for q in other['counts']],[17,5,9,10])
        self.assertEqual(nets[0].keys[0],nets[1].keys[0])
        self.assertEqual(nets[2].cells[0].seen,0)
        self.assertEqual(nets[0].digest(),nets[3].digest())
        self.assertNotIn(0,nets[4].cells)

    def test_only_blind_reopens_if_one_mismatch(self):
        for arm in b.ARMS[1:]:
            net = broken(arm)
            for t in range(176,180):
                net.step([0]*24,int(t==177),t,None,None)
            self.assertFalse(net.log['accepted'])
            self.assertEqual(0 in net.cells,arm=='Blind')
            self.assertEqual(len(net.log['checks']),4)

    def test_equal_truth_preserves_exact_counts_and_priority(self):
        for arm in ('Recall','Borrow'):
            net = broken(arm,'0110')
            for t in range(176,180):
                net.step([0]*24,0,t,None,None)
            if arm=='Recall':
                expected = net.digest()
            else:
                self.assertEqual(net.digest(),expected)

    def test_c71_control_and_recount(self):
        rows = (examples()*3)[:1536]
        ref,_ = b.parent.train('Recall',rows)
        rec,_ = b.train('Recall',rows)
        self.assertEqual(ref['trace'],rec['trace'])
        self.assertEqual(ref['stages'],rec['stages'])
        self.assertEqual(ref['end'],rec['end'])
        check.replay(rec,[x+y for x,y in rows],0,'Recall')
        rec['events'][0]['restored'] = 'bad'
        with self.assertRaises(AssertionError):
            check.replay(rec,[x+y for x,y in rows],0,'Recall')


if __name__=='__main__':
    unittest.main()
