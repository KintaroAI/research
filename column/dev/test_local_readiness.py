"""C80 synthetic checks of the release criterion, timing and accounting."""
import unittest

import local_readiness as p
import check_local_readiness as audit
from test_reopen_links import examples


def synthetic():
    # Only target zero is guaranteed identical to the initial leading pair.
    fixed = [[0,1,2,3] for _ in range(8)]
    data = dict(initial=fixed,upper=fixed,mapping=list(range(24)),assignment=list(reversed(range(8))))
    rows = [(x,[0]*16,y,[y[j]^y[(j+2)%8] for j in range(8)]) for x,y in (examples()*4)[:2048]]
    return data,rows


class Readiness(unittest.TestCase):
    def test_gate_requires_coverage_and_no_contradiction(self):
        node = p.Node([0,1,2,3])
        leader = node.bank.cells[node.bank.lead]
        for i in range(32):
            leader.teach(i%3,int(i%3!=0))
        self.assertFalse(node.ready())
        leader.teach(3,0)
        self.assertTrue(node.ready())
        leader.teach(3,1)
        self.assertFalse(node.ready())
        other = p.Node([0,1,2,3])
        for i in range(32):
            self.assertFalse(other.ready())
            other.bank.cells[0].teach(i%4,int(i%4==3))
        self.assertTrue(other.ready())

    def test_feedback_and_frozen_inputs(self):
        history = []
        class Spy:
            def __init__(self,k):
                self.k = k
            def predict(self,x):
                history.append(('call',self.k,x))
                return 1,[]
            def feedback(self,x,correct):
                history.append(('feedback',self.k,correct))
        frozen = {0:[0,'0000'],1:[0,'1111']}
        nodes = {i:Spy(i) for i in range(2,10)}
        sent,_ = p.scene(nodes,frozen,[0]*24,[0]*16,list(range(24)),[0]*8,[1]*8)
        self.assertEqual(sent,[0]+[1]*7)
        self.assertEqual([v[0] for v in history],['call']*8+['feedback']*8)
        self.assertEqual(history[7][2],sent+[0]*16)
        self.assertEqual([r[2] for r in history[8:]],[False]*6+[True]*2)

    def test_individual_stop_and_yoked_cost(self):
        data,rows = synthetic()
        when = [128,256,384,512,640,768,896,1024]
        rec,_ = p.train('Yoked',data,rows,when)
        self.assertEqual(rec['stops'],when)
        self.assertEqual([u['start'] for u in rec['logs'][8:]],list(reversed(when)))
        self.assertEqual(rec['costs']['bottom'],sum(when))
        self.assertEqual(rec['costs']['upper'],16384-sum(when))
        self.assertEqual(rec['costs']['frozen'],16384-sum(when))
        self.assertEqual(rec['costs']['peak'],48)
        self.assertEqual(len(rec['logs'][0]['trace']),128)
        top = rec['logs'][15]
        self.assertEqual(p.snapshot(top,128,data['upper'][7])[1],'....')
        saved = rec['logs'][0]['blocks'][0]['state']
        for t in range(128,2048):
            self.assertEqual(int(rec['messages'][t][0]),p.forecast(saved,rows[t][0]))

    def test_independent_release_and_tamper(self):
        data,rows = synthetic()
        rec,_ = p.train('Ready',data,rows)
        stop = rec['stops'][0]
        self.assertEqual(stop,128)
        self.assertEqual(rec['logs'][15]['start'],stop)
        log = rec['logs'][0]
        audit.replay(log,[x+y for x,_,y,_ in rows[:stop]],data['initial'][0],0,True)
        log['blocks'][0]['ready'] = False
        with self.assertRaises(AssertionError):
            audit.replay(log,[x+y for x,_,y,_ in rows[:stop]],data['initial'][0],0,True)

    def test_missing_updates_fail_late_gate(self):
        s = dict(swaps=dict(joint=2000,conflicts=2000,noise_flips=0),
                 blocks=[dict(bottom=[True]*8,paths=[True]*8,upper=[0]*8)],
                 late=dict(n=4095,errors=0))
        self.assertFalse(p.passes(s))
        s['late']['n'] += 1
        self.assertTrue(p.passes(s))
        self.assertEqual(p.totals([])['errors'],0)


if __name__=='__main__':
    unittest.main()
