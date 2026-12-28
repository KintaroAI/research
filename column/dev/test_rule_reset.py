"""C70 synthetic observations and alarm boundary tests."""
import unittest

import check_rule_reset as check
import rule_reset as r
from test_reopen_links import examples


class Reset(unittest.TestCase):
    def test_guard_needs_32_checks_full_coverage_and_consistency(self):
        for law in check.audit.RULES:
            cell = r.base.Local(True)
            for k in range(31):
                cell.teach(k%4,law[k%4])
            self.assertFalse(r.trusted(cell))
            cell.teach(3,law[3])
            self.assertTrue(r.trusted(cell))
            cell.teach(0,1-law[0])
            self.assertFalse(r.trusted(cell))
        incomplete = r.base.Local(True)
        for _ in range(40):
            incomplete.teach(0,1)
        self.assertFalse(r.trusted(incomplete))

    def test_only_requested_memory_changes(self):
        for arm in r.ARMS:
            net,sorter = r.core.Revisable(),r.base.Sorter()
            net.reopen([0,1,2,3])
            for k in range(32):
                x = [k%2,k//2%2]+[0]*22
                y = x[0]^x[1]
                guess,_ = net.predict(x,2)
                net.feedback(guess==y)
                sorter.observe(x,y,sum(x))
            leader,old_vote = net.lead,net.vote
            guess,entry = net.predict([0]*24,2)
            ids = entry[0]
            self.assertEqual(leader,ids[0])
            r.reset(net,sorter,arm)
            self.assertEqual(net.vote,old_vote)
            self.assertEqual(net.lead,leader)
            self.assertEqual(len(net.cells),6)
            report = net.feedback(False)
            self.assertEqual(report,1-guess)
            sorter.observe([0]*24,report,0)
            n = 1 if arm in ('Senders','Both') else 33
            self.assertTrue(all(sum(lo+hi)==n for lo,hi in sorter.bins))
            if arm in ('Votes','Both'):
                for key,c in net.cells.items():
                    self.assertEqual(c.seen,int(key in ids))
                    self.assertEqual(c.balance,int(key in ids))
                    self.assertEqual(c.counts[0][report],int(key in ids))
            else:
                self.assertEqual(net.cells[leader].seen,33)

    def test_trigger_and_current_sample_are_replayed(self):
        rows = examples()+examples()[:384]
        for k in (32,110,480):
            x,y = rows[k]
            rows[k] = x,[1-y[0]]+y[1:]
        records = {}
        for arm in r.ARMS:
            record,_ = r.train(arm,rows)
            records[arm] = record
            self.assertEqual(record['alarms'][0],dict(scene=33,leader=0,seen=32))
            self.assertEqual(record['trace'][0][:33],records['Support']['trace'][0][:33])
            check.replay(record,[x+y for x,y in rows],0,arm)
        self.assertNotEqual(records['Votes']['trace'][0][33],records['Support']['trace'][0][33])
        first = {k:v['stages']['128']['scores'][0] for k,v in records.items()}
        self.assertEqual(first['Support'],first['Votes'])
        self.assertEqual(first['Senders'],first['Both'])
        self.assertNotEqual(first['Support'],first['Senders'])
        records['Both']['alarms'][0]['scene'] += 1
        with self.assertRaises(AssertionError):
            check.replay(records['Both'],[x+y for x,y in rows],0,'Both')

    def test_support_is_unchanged_through_scene_640(self):
        rows = examples()+examples()[:384]
        original,_,_ = r.prior.train('Support',rows[:640])
        record,_ = r.train('Support',rows)
        self.assertEqual(record['stages']['640']['before'],original['end'])
        self.assertEqual([h[:640] for h in record['trace']],original['trace'])
        self.assertEqual(record['budget']['counts'],172032)
        self.assertEqual(record['budget']['calls'],16384)
        self.assertEqual(record['stages']['896']['sender_bins'],0)
        detail,_ = r.evaluate(record,rows,rows[:256],list(range(24)),'Static')
        self.assertEqual(detail['post']['n'],5120)
        self.assertEqual(detail['first']['n'],2048)
        self.assertEqual(detail['extra']['n'],3072)
        for j,d in enumerate(detail['receivers']):
            for t,v in zip(r.DATES[2:],d['access'],strict=True):
                self.assertEqual(v,check.access(record,j,t,[j,(j+1)%8]))


if __name__=='__main__':
    unittest.main()
