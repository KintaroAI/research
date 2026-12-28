"""C95 tests for second-check selection, measurement and independent reconstruction."""
from copy import deepcopy
from random import Random
import unittest

import second_check as p
import check_second_check as audit
from test_relative_messages import synthetic


def exercise(k):
    spec,rows = synthetic()
    practice = deepcopy(rows[:1024])
    if k==4:
        rng = Random(37)
        for i in range(1,1024):
            x = practice[i-1][0].copy()
            for idx in rng.sample(range(24),k):
                x[idx] ^= 1
            y = [x[j]^x[(j+1)%8]^spec['signs'][j] for j in p.N]
            practice[i] = (x,practice[i][1],y,p.c89.old.relations(y,2))
    records,stats = {},{}
    for arm in p.ARMS:
        stream = p.c81.live([(x,h,None,z) for x,h,y,z in practice],False)
        args = spec['initial'],spec['top'],spec['mapping'],stream
        rec,_ = p.c92.train(*args) if arm=='Ranked' else p.train(*args,arm,37,k)
        records[arm] = rec
        stats[arm] = p.c92.score('Ranked',rec,spec,practice,rows[1024:])
    return spec,practice,rows[1024:],records,stats


class SecondTests(unittest.TestCase):
    def test_pair_budget_and_leader_fallback(self):
        node = p.Node([0,1,2,3],[0]*24)
        bank = node.bank
        leader,ordinary = bank.choose(2)
        eligible = dict(lead=4,top=[3,2,1],ready=False)
        assigned = bank.assign('Target',eligible,'unused')
        self.assertNotIn(assigned,(leader,ordinary))
        before = bank.digest()
        guess,entry = node.predict([0]*24)
        self.assertEqual((guess,entry[0],bank.ordinary),(0,[leader,assigned],ordinary))
        self.assertEqual(before,bank.digest())
        p.c87.learn(node,[1]*24,1,False)
        self.assertEqual(before,bank.digest())
        bank.lead = assigned
        self.assertEqual(bank.choose(2),[assigned,leader])
        bank.lead = leader
        self.assertIsNone(bank.assign('Target',dict(eligible,lead=3),'unused'))
        self.assertEqual(bank.choose(2),[leader,ordinary])

    def test_new_pair_after_revision(self):
        node = p.Node([0,1,2,3],[0]*24)
        node.counts[7],node.counts[9] = 5,4
        ranked = p.c92.candidate(node)
        self.assertFalse(ranked['present'])
        node.revise(128)
        wanted = p.base.INDEX[(7,9)]
        self.assertEqual(node.bank.assign('Target',ranked,'unused'),wanted)
        self.assertEqual(node.bank.cells[wanted].seen,0)
        picks = {node.bank.assign('Lottery',ranked,f'blind-{i}') for i in range(100)}
        self.assertEqual(picks,set(node.bank.cells))
        with self.assertRaises(AssertionError):
            node.bank.assign('Target',dict(ranked,ready=True),'unused')

    def test_true_pair_opportunity_loss(self):
        def row(baseline):
            return dict(logs=[dict(trace=[[[1,0 if baseline else 2]]] * 128,
                ordinary=[0]*128,blocks=[{}])] * 8,accepted=['11111111']*128)
        def item():
            return dict(costs=dict(active=1024,extra_previous=2048),
                cells=[dict(target=list(p.base.PAIRS[0]),blocks=[dict(exact=False),dict(exact=True)]) for _ in p.N])
        stats = {a:item() for a in p.ARMS}
        ref,rec = row(True),row(False)
        for record in (rec,ref):
            log = record['logs'][0]
            log['trace'] = ref['logs'][0]['trace'][:128]+log['trace']
            log['blocks'] = [dict(next=2),{}]
            log['ordinary'] *= 2
            record['accepted'] *= 2
        stats['Target']['costs'].update(active=2048,extra_previous=4096)
        p.account('Target',rec,stats,ref)
        cell = stats['Target']['cells'][0]
        self.assertEqual(cell['shared']['missed'],128)
        self.assertEqual(cell['blocks'][1]['practice']['hurt'],128)
        self.assertEqual(cell['blocks'][1]['practice']['stolen'],128)
        self.assertEqual(cell['blocks'][1]['practice']['helped'],0)

    def test_replay_with_hidden_targets_and_corruption(self):
        for k in (1,4):
            spec,walk,tests,records,stats = exercise(k)
            restored = {}
            def inspect(a,rec):
                return audit.inspect(a,rec,walk,tests,spec['top'],spec['mapping'],spec['initial'],
                    spec['layout'],spec['signs'],spec['components'],'37',str(k))
            for arm,record in records.items():
                restored[arm] = inspect(arm,record)
                if arm!='Ranked':
                    false = deepcopy(record)
                    false['logs'][0]['ordinary'][0] += 1
                    with self.assertRaises(AssertionError):
                        inspect(arm,false)
                    false = deepcopy(record)
                    b = next(b for log in false['logs'] for b in log['blocks'] if b.get('next') is not None)
                    b['next'] = -1
                    with self.assertRaises(AssertionError):
                        inspect(arm,false)
            impact = p.compare(records,stats,tests)
            self.assertEqual(impact,audit.impact(records,restored,tests))
            self.assertEqual(stats,restored)
            for j in p.N:
                common = [stats[a]['cells'][j]['shared'] for a in p.ARMS]
                self.assertEqual(len({(v['accepted'],v['end']) for v in common}),1)
            if k==1:
                self.assertEqual(stats['Ranked']['frozen']['test'],0)

    def test_sources_and_material_transfer(self):
        self.assertEqual([p.parent(s) for s in p.SEEDS],[int(audit.base_id(s)) for s in audit.SEEDS])
        def run(gain):
            def item(ok):
                return dict(cells=[dict(bad=False,shared=dict(exact=ok),blocks=[dict(exact=ok)])]*8,
                    costs=dict(active=100,frozen=8092),blocks=[0]*8,frozen=dict(exact=8,paths=[True]*8,
                    test=0 if ok else gain,lower=0,swaps=dict(conflicts=2048,joint=2048,noise_flips=0)))
            return dict(Ranked=item(False),Target=item(True),Lottery=item(False),
                impact=dict(Target=dict(frozen=dict(lost=0,fixed=gain),live=dict(lost=0,fixed=0))))
        layouts = {s:dict(stats={k:run(41) for k in audit.COUNTS}) for s in audit.SEEDS}
        def judge():
            result = p.judge(layouts)
            self.assertEqual(result,audit.report(layouts))
            return result['4']
        self.assertTrue(judge()['benefit'])
        layouts['9501']['stats']['4'] = run(40)
        self.assertFalse(judge()['benefit'])
        layouts['9501']['stats']['4'] = run(41)
        layouts['9501']['stats']['4']['Target']['cells'][0]['bad'] = True
        self.assertFalse(judge()['safe'])


if __name__=='__main__':
    unittest.main()
