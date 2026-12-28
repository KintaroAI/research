"""C77. Verify that forecasts can draw on guesses while protection cannot."""
import unittest
from itertools import product
import check_remembered_guesses as audit
import remembered_guesses as p
from test_reopen_links import examples


def install(arm):
    net = p.Receiver(arm) if arm.endswith('Guess') else p.old.Receiver(arm)
    for keys,law,scene in [([0,1,2,3],'0110',150),([1,2,3,4],'1001',400)]:
        net.reopen(keys)
        net.lead = p.base.INDEX[tuple(keys[:2])]
        c = net.cells[net.lead]
        for h in range(48):
            c.teach(h%4,int(law[h%4]))
        net.keys[net.lead] = net.priority(c)
        net.step([0]*24,1-int(law[0]),scene,None,None)
    for t in range(401,405):
        net.step([0]*24,0,t,None,None)
    assert net.log['accepted']
    return net


class Guesses(unittest.TestCase):
    def test_priority_and_first_choice_match_one(self):
        for arm in ('','Borrow'):
            n,o = install(arm+'Guess'),install(arm+'One')
            self.assertEqual(n.log['checks'],o.log['checks'])
            self.assertEqual(n.keys,o.keys)
            self.assertEqual(n.choose(2),o.choose(2))
            self.assertEqual(n.cells[0].entries(),o.cells[0].entries())
            self.assertEqual(n.cells[0].seen,0)
            self.assertEqual(n.cells[0].balance,0)
            self.assertEqual(o.cells[0].seen,4)
            self.assertEqual(n.cells[0].counts,[[0,0]]*4)
            n.reopen([1,2,3,4])
            n.reopen([0,1,2,3])
            self.assertEqual(n.cells[0].entries(),'....')

    def test_protection_requires_observation_and_allows_real_correction(self):
        n = install('BorrowGuess')
        c = n.cells[0]
        n.lead = 0
        self.assertEqual(c.entries(),'1001')
        for h,bit in enumerate((0,1,1,0)):
            self.assertFalse(p.prior.reserve(n,list(range(24)),'Support')[1]['supported'])
            c.teach(h,bit)
        self.assertEqual(c.entries(),'0110')
        self.assertEqual(c.minimum(),0)
        self.assertTrue(p.prior.reserve(n,list(range(24)),'Support')[1]['supported'])
        c.teach(0,1)
        self.assertEqual(c.entries(),'.110')
        self.assertFalse(p.prior.reserve(n,list(range(24)),'Support')[1]['supported'])

    def test_changed_index_uses_physical_order_and_two_inputs(self):
        layout = list(reversed(range(24)))
        for h in range(4):
            for sign in (0,1):
                law = p.alter(('0110','1001')[sign],h)
                self.assertIn(tuple(map(int,law)),audit.audit.RULES)
                for i,k in product(range(2),repeat=2):
                    x = [0]*22+[i,k]
                    _,v = p.change_rows([(x,[i^k^sign]*8)],layout,[h]*8)[0]
                    self.assertEqual(v[0],int(law[i*2+k]))
                    self.assertEqual(v[0]!=(i^k^sign),2*i+k==h)

    def test_audit_counts_and_ties(self):
        c = p.Guesses([1,0,0,1])
        b = audit.Remembered([1,0,0,1])
        for h,v in [(1,1),(0,0),(3,1),(2,1),(0,1),(3,1)]:
            b.update(h,v)
            c.teach(h,v)
            self.assertEqual(c.entries(),b.votes())
            self.assertEqual(c.balance,b.reserve)
            self.assertEqual(p.Receiver.priority(c),b.priority)

    def test_full_history_and_tamper(self):
        rows = (examples()*3)[:1536]
        raw = [x+y for x,y in rows]
        rec,_ = p.train('Guess',rows)
        audit.guessed(rec,raw,4,'Guess',{})
        rec['trace'][4][201][1] = 'x'
        with self.assertRaises(AssertionError):
            audit.guessed(rec,raw,4,'Guess',{})


if __name__=='__main__':
    unittest.main()
