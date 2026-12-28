"""Synthetic episodes, communication equivalence, causality and tamper checks for C100."""
from copy import deepcopy
from itertools import product
import unittest

import rule_return as p
import check_rule_return as audit
from test_reopen_practice import synthetic,exercise


def example():
    old,rows = synthetic()
    old['base'] = 123
    earlier,_ = exercise(old,rows,'Relay','Opposite')
    saved = dict(rows=[p.base.bits(x+h) for x,h in rows],cases=dict(Opposite=dict(Relay=earlier)))
    return p.run(11,dict(lower=[],sources={}),dict(stream=[],probes=[],walks={}),old,saved)[1:]


class Return(unittest.TestCase):
    def test_every_report_and_order(self):
        spec,_ = synthetic()
        class Tracked(list):
            def __getitem__(self,key):
                seen.add(key)
                return super().__getitem__(key)
        for order in [list(p.N),[4,1,0,2,5,7,3,6]]:
            links = p.wiring([spec['top'][i] for i in order],spec['mapping'])
            for values in product([0,1],repeat=8):
                reports = [values[i] for i in order]
                for j,wire in enumerate(links):
                    seen = set()
                    alarm,query = p.feedback(wire,Tracked(reports))
                    self.assertEqual(bool(alarm),p.c98.alarm('Relay',wire,reports))
                    self.assertEqual(query,values[j]*values[j-2])
                    self.assertEqual(seen,set(wire if query else wire[:2]))
                    self.assertEqual(alarm is False,values[j]+values[j-2]==0)

    def test_opposite_evidence_and_ambiguity(self):
        spec,_ = synthetic()
        wires = p.wiring(spec['top'],spec['mapping'])
        errors = []
        for bad in product([0,1],repeat=8):
            failed = [bad[j]^bad[(j+2)%8] for j in p.N]
            for j,w in enumerate(wires):
                wrong,_ = p.feedback(w,failed)
                if bad[j-2]==bad[j-6]==0:
                    if wrong is not None:
                        self.assertEqual(wrong,bad[j])
                    else:
                        self.assertTrue(bad[j] and bad[j-4])
                if wrong and not bad[j]:
                    errors.append(j)
        self.assertTrue(errors)

    def test_post_alarm_only_and_slot_consumed(self):
        x = [0]*24
        current = [1,'0110',0]
        past = [2,'1001',1]
        a = p.Sender(current,past)
        self.assertIsNone(a.offer(x))
        self.assertEqual(a.decide('Recall',x,0,None,True),'check')
        for i,wrong in enumerate([None,False,False,None,False,False]):
            self.assertEqual(a.state(),current)
            offered = a.offer(x)
            self.assertEqual(offered,0)
            action = a.decide('Recall',x,0,offered,wrong)
            self.assertEqual(action,'restore' if i==5 else None)
        self.assertIsNone(a.slot)
        self.assertEqual(a.state(),past)
        self.assertEqual(a.decide('Recall',x,0,None,True),'learn')
        self.assertEqual(a.sign,1)
        self.assertEqual(a.slot,past)
        self.assertTrue(all(q.seen==0 for q in a.node.bank.cells.values()))

    def test_reject_on_fourth_even_if_current_right(self):
        x = [0]*24
        current = [1,'0110',0]
        a = p.Sender(current,[2,'0110',0])
        a.decide('Recall',x,0,None,True)
        for fail in [False,True,False,False]:
            action = a.decide('Recall',x,0,a.offer(x),fail)
        self.assertEqual(action,'learn')
        self.assertEqual(a.sign,0)
        self.assertEqual(a.slot,current)
        self.assertEqual(a.age,0)
        self.assertIsNone(a.offer(x))

    def test_replay_variants_and_corruption(self):
        spec,saved,time = example()
        rows = [(list(map(int,r[:24])),list(map(int,r[24:]))) for r in saved['rows']]
        for case,records in saved['cases'].items():
            audit.paid_prefix(records)
            batch = list(audit.c98.data(rows,audit.stable(spec),case))
            for arm,rec in records.items():
                m = audit.verify_case(arm,rec,spec,spec['cases'][case],batch)
                self.assertEqual(m,spec['metrics'][case][arm])
                audit.timing(time[case][arm],rec['events'],rec['logs'])
                if case=='Stay':
                    self.assertEqual(m['costs']['queries'],0)
                    self.assertEqual(rec['end'],spec['start'])
                if case=='Return' and arm=='Recall':
                    self.assertEqual(m['costs']['active'],0)
                    self.assertEqual(rec['slots'],[None]*8)
                    self.assertGreater(m['costs']['checking'],8)
                if case=='Novel' and arm=='Recall':
                    self.assertEqual(m['cells'][0]['events'][0]['result'],-1)
                    self.assertFalse(m['cells'][4]['events'][0]['restore'])
                    for key in ('checks','slot','anchor','relay'):
                        bad = deepcopy(rec)
                        if key=='checks':
                            bad['events'][0][0]['checks'][0][0]^=1
                        elif key=='slot':
                            bad['events'][4][0]['slot'][2]^=1
                        elif key=='anchor':
                            bad['logs'][4][0]['anchor']^=1
                        else:
                            bad['costs']['relay']+=1
                        with self.assertRaises(AssertionError):
                            audit.verify_case(arm,bad,spec,spec['cases'][case],batch)
        all_rows = {str(k):spec for k in p.SEEDS}
        self.assertEqual(p.judge(all_rows),audit.decide(all_rows))


if __name__=='__main__':
    unittest.main()
