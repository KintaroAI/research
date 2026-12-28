"""Synthetic checks for C104. No inherited data required."""
from copy import deepcopy
import unittest

import check_fixed_start as audit
import fixed_start as p
from test_rule_return import example


def intervention(name,accepted=False,a=(3,9),b=(9,15)):
    x = [0]*24
    old = [p.base.INDEX[a],'1001',0]
    current = [p.base.INDEX[b],'0110',0]
    q = p.Sender(current,old,name)
    assert q.observe(x,0,None,True)=='check'
    for step in range(4):
        assert q.state()==current
        offer = q.offer(x)
        assert offer==1
        action = q.observe(x,0,offer,accepted)
        if step<3:
            assert action is None
    assert (action=='restore')==(accepted or name.startswith('Blind'))
    if action=='restore':
        assert q.state()==old and q.slot is None
        assert q.observe(x,1,None,True)=='learn'
        assert q.slot==old
    else:
        assert q.slot==current
    assert q.age==0 and q.sign==0 and q.key is None
    assert all(v.seen==0 for v in q.node.bank.cells.values())
    return sorted({i for k in q.node.bank.cells for i in p.base.PAIRS[k]})


def panel(checked_a,checked_b,blind_a,blind_b):
    def metric(loss):
        cell = dict(events=[dict(restore=False)],live=loss,late=0,test=0)
        return dict(cells=[cell],outside=0,test=dict(collateral=0))
    arms = dict(Recall=metric(checked_b),CheckA=metric(checked_a),CheckB=metric(checked_b),
                Blind=metric(blind_a),BlindB=metric(blind_b))
    return dict(cases={k:dict(novel=[0]) for k in ('Mixed','Fresh')},
                metrics={k:deepcopy(arms) for k in ('Mixed','Fresh')})


class Start(unittest.TestCase):
    def test_local_id_on_rejection_and_after_restoration(self):
        for passed in [True,False]:
            for name in p.ARMS:
                old = name in ('CheckA','Blind') or name=='Recall' and passed
                self.assertEqual(intervention(name,passed),[0,1,3,9] if old else [0,1,9,15])

    def test_distinct_ids_can_pad_to_the_same_bank(self):
        for name in p.ARMS:
            self.assertEqual(intervention(name,False,(0,1),(1,3)),[0,1,2,3])

    def test_walk_disjoint_and_redraw(self):
        rows = ['0'*40]*1280+['1'*40]*512
        count,walk = p.fresh(7,rows)
        self.assertEqual(count,1)
        x = rows[0]
        for s in walk:
            self.assertEqual(sum(u!=v for u,v in zip(x[:24],s[:24])),4)
            x = s
        rows[-1] = walk[0]
        n,different = p.fresh(7,rows)
        self.assertGreater(n,1)
        self.assertNotIn(walk[0][:24],[s[:24] for s in different])

    def test_isolation_is_set_in_advance(self):
        choices = list(p.rules('Novel',[None,3,4,None,None,None,None,None]))
        self.assertEqual(len(choices),11)
        for name,policies in choices:
            self.assertEqual(policies,audit.policy(name))
        self.assertEqual(dict(choices)['CheckB@2'],['Recall']*2+['CheckB']+['Recall']*5)

    def test_exact_decomposition_and_gates(self):
        for values,label in [((11,18,10,17),'inputs'),((17,18,10,11),'timing'),((14,18,10,14),'mixed')]:
            d = panel(*values)
            layouts = {str(k):d for k in p.SEEDS}
            v = p.judge(layouts)
            self.assertEqual(v,audit.judge(layouts))
            self.assertEqual(v['dominant'],label)
            self.assertEqual((v['inputs'],v['timing']),('A','blind'))
            d['metrics']['Fresh']['Blind']['cells'][0]['test'] = 2
            self.assertEqual(p.judge(layouts)['inputs'],'neither')
            self.assertEqual(p.judge(layouts)['timing'],'neither')

    def test_entire_synthetic_replay_and_corruption(self):
        old,saved,_ = example()
        seed,table,records,times = p.run(11,old,saved)
        costs = audit.verify(seed,old,saved,table,records,times)
        self.assertEqual(costs['reports'],31*8*1280)
        layouts = {str(k):table for k in p.SEEDS}
        self.assertEqual(p.judge(layouts),audit.judge(layouts))
        mixed = records['cases']['Mixed']
        j, = table['cases']['Mixed']['novel']
        batch = list(audit.c98.data([(list(map(int,v[:24])),list(map(int,v[24:]))) for v in saved['rows']],
                                   audit.stable(table),'Mixed'))
        for field in ('origin','anchor','checks','reserved','initial'):
            rec = deepcopy(mixed['BlindB'])
            if field=='origin':
                rec['origins'][j][0] = table['slots'][j][0]
            elif field=='anchor':
                rec['logs'][j][0]['anchor'] ^= 1
            elif field=='checks':
                rec['events'][j][0]['checks'][0][0] ^= 1
            elif field=='reserved':
                rec['reserved'][j] = table['start'][j][0]
            else:
                rec['logs'][j][0]['initial'].reverse()
            with self.assertRaises(AssertionError):
                audit.verify_case(['BlindB']*8,rec,table,table['cases']['Mixed'],batch)
        mixed['CheckB']['upper'][0] = 'corrupted'
        with self.assertRaises(AssertionError):
            p.audit_paths('Mixed',table['cases']['Mixed'],mixed)


if __name__=='__main__':
    unittest.main()
