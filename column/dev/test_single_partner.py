"""CPU fixtures for C66."""
import unittest

import check_single_partner as recount
import single_partner as p


class SinglePartner(unittest.TestCase):
    def test_population_uses_all_24_bits(self):
        population = p.population()
        self.assertEqual(population,recount.population())
        self.assertGreater(population['single'],0)
        self.assertEqual(population['double'],2*population['single'])
        self.assertEqual(population['unrelated'],0)
        self.assertLess(population['single'],2*population['sd'])

    def test_same_targets_and_late_examples(self):
        layout = p.four.setup(7)['layout']
        baseline = list(p.prior.generate(7,layout,'Fair'))
        independent = list(p.independent(7,layout,False))
        invisible = list(p.independent(7,layout,True))
        self.assertEqual(independent[384:],baseline[384:])
        self.assertNotEqual(independent[:128],baseline[:128])
        self.assertNotEqual(independent,invisible)
        for (x,y),(a,b),(z,_) in zip(independent,baseline,invisible,strict=True):
            self.assertEqual(y,b)
            self.assertEqual(x,z)
            self.assertEqual([x[k] for k in layout[:8]],[a[k] for k in layout[:8]])

    def test_partner_always_pivotal(self):
        layout = list(range(24))
        rows = [([a,b]+[0,1]*11,[a^b]*8) for a,b in [(0,0),(0,1),(1,0),(1,1)]*32]
        s = p.base.Sorter()
        for x,y in rows:
            s.observe(x,y[0],sum(x))
        scores = s.order()
        rec = dict(Adjusted=dict(scores=[scores]*8))
        values = p.discovery(rows,layout,rec)
        expected = recount.diagnose([x+y for x,y in rows],0,layout,scores['Adjusted'])
        self.assertEqual(expected,values[0])
        for op in values[0]['pair']:
            self.assertEqual(op['none'],0)
            self.assertEqual(op['pivotal'],128)
            self.assertEqual(op['contrast'],32)
            self.assertEqual(op['single'],32)

    def test_progress_uses_state_before_next_target(self):
        data = [([0,1]+[0]*22,[1]*8)]
        trace = [[[[0,1],'0000' if t<=128 else '0110',0,0] for t in range(640)]]
        snapshots = {'384':[[0,'0110',0,0]],'640':[[0,'0110',0,0]]}
        rec = dict(trace=trace,snapshots=snapshots)
        result = p.progress(rec,list(range(24)),data,False)
        self.assertEqual(result['frozen'],{'128':[1],'256':[0],'384':[0],'640':[0]})
        self.assertEqual(result['stable'],[1])
        trace[0][639][1] = '011.'
        self.assertEqual(p.progress(rec,list(range(24)),data,False)['stable'],[512])
        snapshots['640'][0][0]=1
        self.assertEqual(p.progress(rec,list(range(24)),data,False)['stable'],[None])

    def test_hidden_control_and_two_blocks(self):
        cases = {}
        for seed in (6501,6502,6601,6602):
            for task in p.TASKS:
                stats, calls, extra = {}, {}, {}
                for arm in p.POLICIES:
                    retained = 0 if arm!='Adjusted' else (8 if task=='Aligned' else 6)
                    misses = int(arm!='Adjusted')
                    stats[arm] = dict(receivers=[dict(retained=i<retained,errors=misses,fair=misses)
                                                 for i in range(8)],
                                      broken=dict(errors=8*misses),
                                      probes=dict(after=dict(broken_fair=dict(errors=8*misses))))
                    calls[arm] = [(misses,0)]*8
                    extra[arm] = dict(frozen={'640':[misses]*8})
                diag = ([[dict(signed={'Adjusted':[5,-5]})]] if task=='Aligned'
                        else [dict(pair=[dict(none=1,single=2,double=3)])])
                cases[f'{seed}-{task}'] = dict(stats=stats,progress=extra,diagnostics=diag,
                                              checks=p.prior.comparisons(stats,calls))
        result = p.decisions(cases)
        self.assertEqual(result,recount.decision(cases))
        self.assertTrue(result['adopt'])
        self.assertTrue(result['multiplicity'])
        self.assertFalse(result['directional'])
        cases['6601-Hidden']['checks']['Adjusted']['Raw']['left'] = 16
        self.assertTrue(p.decisions(cases)['directional'])
        cases['6501-Independent']['stats']['Adjusted']['receivers'][0]['retained'] = False
        self.assertFalse(p.decisions(cases)['adopt'])


if __name__=='__main__':
    unittest.main()
