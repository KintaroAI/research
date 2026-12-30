"""F376 synthetic qualification, replay and paired outcome checks."""
import unittest

import numpy as np

import audit376 as audit
import prekey_index as index
import subword_width as study
import width_panel as panel
import width_probe as probe
from test_subword_prekeys import Long,StoryBank,Prekeys

eq = np.testing.assert_array_equal


class Width(unittest.TestCase):
    def test_budget(self):
        for k,w in probe.WIDTHS.items():
            self.assertEqual(list(probe.counts(24576,w)),audit.BUDGET[k])
            self.assertEqual(probe.counts(24576,w),index.tree.tree.cost(24576,w))
        with self.assertRaises(AssertionError):
            probe.counts(1024,32)
        with self.assertRaises(AssertionError):
            probe.counts(384,256)

    def test_paired_banks(self):
        for pilot,n,size in [(True,256,384),(False,3840,24576)]:
            plan = panel.plan(pilot)
            label,a,b = probe.shared.visibility(plan)
            eq(plan['bank'].shape,(2,size))
            eq(plan['query'].shape,(2,n))
            self.assertEqual(len(set(plan['bank'][0])&set(plan['bank'][1])),size-n//2)
            self.assertTrue((label[a]>=0).all() and (label[b]<0).all())
            eq(plan['query'].ravel()[a],plan['query'].ravel()[b])
            if not pilot:
                for u,v in zip(audit.assignment(plan),(label,a,b),strict=True):
                    eq(u,v)

    def test_duplicates_in_any_offset(self):
        x = np.arange(288,dtype='u2')
        bad = x+400
        bad[:64] = x[64:128]
        q = x+800
        q[160:256] = x[160:256]
        active = [({'doc':str(i)},z) for i,z in enumerate((x,bad,q,x+1200))]
        fill = [({'doc':str(i)},z) for i,z in enumerate((x[:64]+2000,x[:64],x[:64]+2600))]
        a,b = panel.select(active,fill)
        self.assertEqual([r['doc'] for r,z in a],['0','3'])
        self.assertEqual([r['doc'] for r,z in b],['2'])

    def test_assignment_damage(self):
        plan = panel.plan(False)
        plan['bank'][1,0] = plan['bank'][1,1]
        with self.assertRaises(AssertionError):
            probe.shared.visibility(plan)
        with self.assertRaises(AssertionError):
            audit.assignment(plan)

    def test_full_and_narrower_paths(self):
        rng = np.random.default_rng(71)
        keys = rng.normal(size=(384,128)).astype('f2')
        bank = (index.build(keys),keys)
        x = keys[rng.permutation(len(keys))[:64]]
        trace = {'used':np.tile(np.array([7,7,8,5,0]),(2,32,1)),'info':np.zeros((2,3))}
        for k in probe.WIDTHS:
            ranking,z = study.learned([bank,bank],x,k)
            trace.update(z)
            for suffix,width in zip(('path','leaf'),probe.counts(384,probe.WIDTHS[k]),strict=True):
                self.assertEqual(z[k+'-'+suffix].shape,(2,32,width))
        eq(study.learned([bank,bank],x,'Scan')[0],ranking)
        eq(ranking.reshape(-1,4)[:,0],np.argmax(index.unit(x)@index.unit(keys).T,axis=1))
        probe.paths(384,trace)
        trace['W64-leaf'][0,0,0] = trace['W64-leaf'][0,0,1]
        with self.assertRaises(AssertionError):
            probe.paths(384,trace)

    def test_transition_accounting(self):
        def fake(a,b):
            hit = np.array(a)
            return dict(found=(hit>0),correct=(hit>0),Guard=np.asarray(b,dtype='f8'))
        x,y = fake([1,0,1,0],[1,2,1,1]),fake([1,1,0,0],[2,1,3,3])
        active = np.array([2,0,1,3])
        details = probe.transitions(x,y,active)
        as_row = lambda v:dict(hit=v['found'].astype(int),correct=v['correct'],cost=v['Guard'])
        self.assertEqual(details,audit.levels(as_row(x),as_row(y)))
        self.assertEqual(details['added']['saved'],.5)
        self.assertEqual(details['lost']['saved'],-.25)
        self.assertEqual(sum(t['n'] for t in details.values()),4)
        same = probe.transitions(x,x,active)
        self.assertEqual(same['added']['n']+same['lost']['n'],0)

    def test_interval_and_gates(self):
        x = np.random.default_rng(48).integers(-1,2,size=3840)
        actual = probe.interval(x)
        eq(actual['ci95'],audit.paired(x)['ci95'])
        self.assertEqual(probe.shared.checks(),8)
        with self.assertRaises(AssertionError):
            probe.interval(x[:1536])

    def test_source_kept_implies_covered(self):
        rng = np.random.default_rng(123)
        keys = rng.normal(size=(768,128)).astype('f2')
        q = rng.normal(size=(96,128)).astype('f2')
        scan = index.scan(keys,q)
        tree = index.build(keys)
        for width in probe.WIDTHS.values():
            _,seen,rank = index.search(tree,keys,q,width)
            for candidates,visited,final in zip(scan,seen,rank,strict=True):
                self.assertTrue(set(candidates).intersection(visited)<=set(final))


if __name__=='__main__':
    unittest.main()
