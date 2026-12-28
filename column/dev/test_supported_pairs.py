"""C69 synthetic tests for consistency, priority, scope and switched labels."""
import unittest

import check_supported_pairs as check
import supported_pairs as s
from test_reopen_links import examples


def fixture(table):
    net = s.core.Revisable()
    net.reopen([7,8,9,10])
    leader = net.cells[net.lead]
    for symbol,bit in enumerate(table):
        leader.teach(symbol,bit)
    return net


class Support(unittest.TestCase):
    def test_any_rule_requiring_both_inputs_can_qualify(self):
        for law in check.audit.RULES:
            keep,decision = s.reserve(fixture(law),[0]*24,'Support')
            self.assertEqual(keep,[0,1,7,8])
            self.assertEqual(decision,dict(seen=4,errors=0,supported=True,reserved=True,override=True))
        for table in ([0,1,1],[0,0,1,1],[],[1]*4):
            net = fixture(table)
            self.assertEqual(s.reserve(net,[0]*24,'Support')[0],[0,1,2,3])
            self.assertEqual(s.reserve(net,[0]*24,'Always')[0],[0,1,7,8])

    def test_one_contradiction_removes_support_even_with_majority(self):
        net = fixture([0,1,1,0])
        leader = net.cells[net.lead]
        for _ in range(24):
            leader.teach(0,0)
        leader.teach(0,1)
        self.assertEqual(leader.entries(),'0110')
        self.assertEqual(s.reserve(net,[0]*24,'Support')[1],
                         dict(seen=29,errors=1,supported=False,reserved=False,override=False))

    def test_ranked_fill_and_unforced_control(self):
        net = fixture([0,1,1,0])
        values = [0]*24
        values[14],values[7] = 3,4
        self.assertEqual(s.reserve(net,values,'Support')[0],[0,7,8,14])
        self.assertEqual(s.reserve(net,values,'Cumulative')[0],[0,1,7,14])
        self.assertEqual(s.reserve(net,values,'Open')[0],list(range(24)))
        values[8] = 1
        self.assertFalse(s.reserve(net,values,'Support')[1]['override'])

    def test_c68_equal_until_first_protection_and_no_change_cue(self):
        rows = examples()
        original,_ = s.core.train('Cumulative',rows)
        control,_,_ = s.train('Cumulative',rows)
        self.assertEqual(control,original)
        fixed,d,_ = s.train('Support',rows)
        shifted = rows[:384]+s.shift(rows[384:])
        changed,e,_ = s.train('Support',shifted)
        self.assertEqual(set(d),{'256','384','512'})
        self.assertEqual(d['384'],e['384'])
        self.assertEqual(control['stages']['128'],fixed['stages']['128'])
        self.assertEqual(fixed['stages']['384'],changed['stages']['384'])
        for a,b,c in zip(control['trace'],fixed['trace'],changed['trace'],strict=True):
            self.assertEqual(a[:256],b[:256])
            self.assertEqual(b[:385],c[:385])
        events = [x+y for x,y in shifted]
        check.replay(changed,e,events,0,'Support')
        e['512'][0]['supported'] ^= True
        with self.assertRaises(AssertionError):
            check.replay(changed,e,events,0,'Support')

    def test_new_probe_and_disagreements_use_rotated_labels(self):
        rows = examples()
        record,_,_ = s.train('Open',rows)
        rotated = rows[:384]+s.shift(rows[384:])
        # Make the first receiver keep the old exact table at all times.
        for i in range(640):
            record['trace'][0][i] = [[0,1],'0110',0,0]
        for t in ('384','512'):
            for side in ('before','after'):
                record['stages'][t][side]['leaders'][0] = [0,'0110',0,0]
        record['end']['leaders'][0] = [0,'0110',0,0]
        stats,_ = s.changed(record,rotated,s.shift(rows[:256]),list(range(24)))
        first = stats['receivers'][0]
        self.assertEqual(first['stale'],256)
        self.assertEqual(first['stale_errors'],128)
        self.assertEqual(first['disagree'],128)
        self.assertEqual(first['errors'],128)
        self.assertEqual(first['frozen']['640'],128)


if __name__=='__main__':
    unittest.main()
