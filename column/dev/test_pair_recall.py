"""C71 synthetic rule transitions, failed matches, costs and old controls."""
import unittest

import check_pair_recall as audit
import pair_recall as p
from test_reopen_links import examples


def train_exact(net,pair):
    k = p.base.INDEX[pair]
    c = net.cells[k]
    for t in range(64):
        c.teach(t%4,[0,1,1,0][t%4])
    net.keys[k] = net.priority(c)
    net.lead = k


def broken(arm):
    net = p.Receiver(arm)
    net.reopen([0,1,2,3])
    train_exact(net,(0,1))
    net.step([0]*24,1,100,None,None)
    net.reopen([1,2,4,5])
    train_exact(net,(1,2))
    net.step([0]*24,1,200,None,None)
    return net


class Recall(unittest.TestCase):
    def test_probation_consumes_challenger_and_discards_rejected_vote(self):
        net = broken('Recall')
        self.assertEqual(net.log['first']['leader'],0)
        self.assertEqual(net.parent.seen,64)
        self.assertEqual(net.parent.entries(),'0110')
        self.assertNotIn(0,net.cells)
        before = sum(c.seen for c in net.cells.values())
        for t in range(201,205):
            entry = net.step([0]*24,int(t==202),t,None,None)
            self.assertEqual(entry[0][1],0)
        self.assertEqual(sum(c.seen for c in net.cells.values()),before+4)
        self.assertEqual(len(net.log['checks']),4)
        self.assertFalse(net.log['accepted'])
        self.assertIsNone(net.log['installed'])
        self.assertIsNone(net.parent)
        self.assertNotIn(0,net.step([0]*24,0,205,None,None)[0])
        self.assertEqual(sum(c.seen for c in net.cells.values()),before+6)

    def test_no_hindsight_and_distinct_reinstatement(self):
        nets = {arm:broken(arm) for arm in p.ARMS}
        for t in range(201,205):
            entries = [net.step([0]*24,0,t,None,None) for net in nets.values()]
            self.assertEqual(entries[1:],3*[entries[1]])
        self.assertEqual(nets['Reset'].log['checks'],[])
        self.assertTrue(nets['Probe'].log['accepted'])
        self.assertNotIn(0,nets['Probe'].cells)
        for arm in ('Recall','Addresses'):
            self.assertEqual(nets[arm].log['installed'],[0,1,2,4])
            self.assertEqual(len(nets[arm].cells),6)
        self.assertEqual(nets['Addresses'].cells[0].seen,0)
        self.assertEqual(nets['Recall'].cells[0].seen,64)
        self.assertEqual(nets['Recall'].cells[0].entries(),'0110')
        self.assertIsNone(nets['Recall'].parent)

    def test_same_index_cannot_trigger_second_alarm(self):
        net = p.Receiver('Recall')
        net.reopen([0,1,2,3])
        train_exact(net,(0,1))
        net.step([0]*24,1,100,None,None)
        net.reopen([1,2,4,5])
        net.reopen([0,1,2,3])
        train_exact(net,(0,1))
        net.step([0]*24,1,200,None,None)
        self.assertIsNone(net.log['second'])
        self.assertEqual(net.log['checks'],[])

    def test_c70_prefix_and_audit_tamper(self):
        rows = (examples()*3)[:1536]
        ref,_ = p.previous.train('Senders',rows[:1024])
        record,_ = p.train('Recall',rows)
        self.assertEqual(ref['trace'],[h[:1024] for h in record['trace']])
        self.assertEqual(ref['end'],record['stages']['1024']['before'])
        self.assertEqual(record['budget']['calls'],24576)
        stream = [x+y for x,y in rows]
        audit.replay(record,stream,0,'Recall')
        record['events'][0]['accepted'] ^= True
        with self.assertRaises(AssertionError):
            audit.replay(record,stream,0,'Recall')


if __name__=='__main__':
    unittest.main()
