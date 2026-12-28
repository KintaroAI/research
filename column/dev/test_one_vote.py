"""C75 synthetic sign retention, fixed verification and compact ballot tests."""
import unittest
import check_one_vote as audit
import one_vote as p
from test_reopen_links import examples


def two_breaks(arm):
    net = p.Receiver(arm)
    def fill(ids,law):
        k = p.base.INDEX[ids]
        cell = net.cells[k]
        for h,n in enumerate((9,27,12,5)):
            for _ in range(n):
                cell.teach(h,int(law[h]))
        net.keys[k] = net.priority(cell)
        net.lead = k
    net.reopen([0,1,2,3])
    fill((0,1),'0110')
    net.step([0]*24,1,256,None,None)
    net.reopen([1,2,4,5])
    fill((1,2),'1001')
    net.step([0]*24,0,450,None,None)
    return net


class OneVote(unittest.TestCase):
    def test_identical_checks_then_different_confidence(self):
        nets = {a:two_breaks(a) for a in p.ARMS}
        for a in ('One','BorrowOne'):
            saved = vars(nets[a].parent)
            self.assertEqual(saved,dict(table=(0,1,1,0)))
        for t in range(451,455):
            history = [net.step([0]*24,0,t,None,None) for net in nets.values()]
            self.assertTrue(all(v==history[0] for v in history))
        for a,net in nets.items():
            self.assertTrue(net.log['accepted'])
            self.assertEqual(net.log['installed'],[0,1,2,4])
            cell = net.cells[0]
            self.assertIsNone(net.parent)
            if a=='Addresses':
                self.assertEqual(cell.seen,0)
                continue
            self.assertEqual(cell.entries(),'1001' if a.startswith('Borrow') else '0110')
            if a in ('One','BorrowOne'):
                self.assertEqual([sum(x) for x in cell.counts],[1,1,1,1])
                self.assertEqual(cell.seen,4)
                self.assertEqual(cell.balance,4)
                self.assertEqual(net.keys[0],(True,True,4,4))
            else:
                self.assertEqual(cell.seen,53)
                self.assertEqual([sum(x) for x in cell.counts],[9,27,12,5])
                self.assertEqual(cell.balance,16)

    def test_complement_gets_four_misses_and_no_reentry(self):
        nets = [two_breaks(a) for a in p.ARMS]
        for t in range(451,455):
            for net in nets:
                net.step([0]*24,1,t,None,None)
        for net in nets:
            self.assertFalse(net.log['accepted'])
            self.assertEqual([c[2] for c in net.log['checks']],[0,0,0,0])
            self.assertIsNone(net.log['installed'])
            self.assertEqual(net.digest(),nets[0].digest())

    def test_compact_vote_has_no_extra_age_or_priority(self):
        a,b = two_breaks('One'),two_breaks('Recall')
        for t in range(451,455):
            for net in (a,b):
                net.step([0]*24,0,t,None,None)
        self.assertLess(a.keys[0],b.keys[0])
        for net in (a,b):
            net.cells[0].teach(0,1)
        self.assertEqual(a.cells[0].entries(),'.110')
        self.assertEqual(b.cells[0].entries(),'0110')

    def test_audit_and_c73_control(self):
        rows = (examples()*3)[:1536]
        a,_ = p.old.train('Borrow',rows)
        b,_ = p.train('Borrow',rows)
        self.assertEqual(a,b)
        q,_ = p.train('One',rows)
        audit.minimal(q,[x+y for x,y in rows],0,'One',{})
        q['stages']['128']['after']['digests'][0] = 'bad'
        with self.assertRaises(AssertionError):
            audit.minimal(q,[x+y for x,y in rows],0,'One',{})


if __name__=='__main__':
    unittest.main()
