"""F205 synthetic tests. Uses no archived scores, data, model or GPU."""
import unittest
from unittest.mock import patch

import numpy as np

import exception_budget as a
import exception_budget_pairs as pair
import exception_budget_study as study
import exception_budget_verify as check


def sample(n, seed=205):
    return np.random.default_rng(seed).standard_normal((128*n,3,64), dtype=np.float32)


class ExceptionTests(unittest.TestCase):
    def test_full_synthetic_audit(self):
        self.assertLess(study.synthetic(),1e-10)

    def test_known_signals(self):
        self.assertEqual(pair.controls(), (4,0))
        # Main layouts use 1..16. Keep this independent fixture separate.
        results = pair.collect(1,first=0)
        scores,error = pair.assess(results,verify=True,count=1,first=0)
        self.assertLess(error,1e-10)
        self.assertEqual(scores['KeyPool'], dict(clustered=4,spread=4,distractors=0))
        self.assertEqual(scores['QueryPool'], dict(clustered=4,spread=4,distractors=4))
        self.assertEqual(scores['QueryFixed']['clustered'],0)
        self.assertEqual(scores['KeyFixed']['spread'],4)

    def test_constant_keys_and_ties(self):
        z = sample(13)
        z[:,1] = 0.
        truth = study.reference(z)
        data = {arm:a.replay(z,arm) for arm in a.ARMS}
        self.assertLess(check.audit(z,0,*truth,data),1e-10)
        for arm in a.ARMS:
            np.testing.assert_allclose(data[arm]['out'],truth[0],atol=1e-12,rtol=0.)
        np.testing.assert_array_equal(data['Immediate']['chosen'][3,0],np.arange(0,256,32))
        np.testing.assert_array_equal(data['QueryPool']['chosen'][3,0],
                                      [0,1,32,33,64,65,96,97])

    def test_both_budget_and_coverage(self):
        z = sample(17)
        packed = {arm:a.replay(z,arm,4) for arm in a.ARMS}
        for arm,r in packed.items():
            for t,log in enumerate(r['events'],1):
                roots = max(0,t-2).bit_count()
                self.assertEqual(log[a.I['roots']],roots)
                self.assertEqual((r['chosen'][t-1] >= 0).sum(),8*roots*(arm != 'Time16'))
            np.testing.assert_array_equal(r['events'][:,a.I['slots']],
                                          packed['Time16']['events'][:,a.I['slots']])
            if arm.startswith(('Key','Query')):
                np.testing.assert_array_equal(r['bank'],packed['KeyFixed']['bank'])

    def test_dynamic_allocation_changes_with_query(self):
        kv,_ = pair.fixture(0,'distractors')
        for arm in ('QueryPool','KeyPool'):
            r = a.Reader(arm)
            for x in kv.reshape(-1,128,2,64):
                r.arrive(x)
            self.assertEqual(len(r.recent),2)
            self.assertEqual(len(r.roots),1)
            before = r.roots[0].positions.copy()
            chosen = np.empty((2,1,8),dtype=np.int64)
            for j,q in enumerate(pair.QUESTIONS[:2]):
                r.read(q,chosen[j])
            self.assertEqual(bool((chosen[0] != chosen[1]).any()),arm == 'QueryPool')
            np.testing.assert_array_equal(before,r.roots[0].positions)

    def test_values_cannot_choose_addresses(self):
        z = sample(11)
        altered = z.copy()
        altered[:,2] *= -1
        for arm in a.ARMS:
            clean, changed = a.replay(z,arm,6),a.replay(altered,arm,6)
            for key in ('bank','chosen','events'):
                np.testing.assert_array_equal(clean[key],changed[key])
            np.testing.assert_allclose(clean['out'],-changed['out'],atol=1e-12,rtol=0.)

    def test_suffix_and_retention(self):
        z = sample(21)
        altered = z.copy()
        altered[9*128:] *= -2.
        for arm in a.ARMS:
            first,other = a.replay(z,arm,1),a.replay(altered,arm,1)
            for key in ('out','bank','chosen','events'):
                np.testing.assert_array_equal(first[key][:9],other[key][:9])
            r = a.Reader(arm)
            for x in z.reshape(-1,128,3,64):
                r.arrive(x[:,1:])
            self.assertEqual(r.live,r.work+2*65536+sum(n.size for n in r.roots))
            self.assertTrue(all(x.flags.owndata for x in r.recent))

    def test_rejected_inputs(self):
        with self.assertRaises(ValueError):
            a.Reader('unknown')
        with self.assertRaises(ValueError):
            a.Reader('KeyPool').read(np.zeros(64))
        with self.assertRaises(ValueError):
            a.replay(sample(1)[1:],'QueryPool')
        with self.assertRaises(ValueError):
            a.replay(sample(1).astype(float),'QueryPool')

    def test_audit_checks_addresses_and_peak(self):
        z = sample(10)
        truth = study.reference(z)
        data = {arm:a.replay(z,arm,2) for arm in a.ARMS}
        data['KeyPool']['chosen'][-1,0,0] = -1
        with self.assertRaises(AssertionError):
            check.audit(z,2,*truth,data)
        data['KeyPool'] = a.replay(z,'KeyPool',2)
        data['QueryRandom']['events'][-1,a.I['peak_bytes']] += 1
        with self.assertRaises(AssertionError):
            check.audit(z,2,*truth,data)

    def test_aggregation(self):
        z = sample(64,61)
        data = {k:np.repeat(v[None],16,axis=0) for k,v in
                zip(('truth','peak','mass'),study.reference(z),strict=True)}
        for arm in a.ARMS:
            for k,val in a.replay(z,arm,1).items():
                data[arm+'_'+k] = np.repeat(val[None],16,axis=0)
        ctrl = {arm:dict(clustered=64,spread=64) for arm in a.ARMS}
        report = study.compare(data,ctrl)
        check.primary(data,report,ctrl)
        self.assertEqual(report['top_n'],132)
        self.assertEqual(report['arms']['KeyPool']['costs']['slots'],19232)
        self.assertEqual(report['arms']['QueryPool']['costs']['reused_logits'],1488)
        costs = report['arms']['KeyPool']['costs']
        self.assertEqual(costs['peak_candidates_at_reads'],80)
        self.assertEqual(costs['peak_candidates'],112)

    def test_stale_or_inadequate_setup(self):
        rule = dict(metric='max',group='native',limit=1e-5,op='<=',min_count=4096)
        setup = dict(prior=1,observations=[dict(rule,value=1e-6,count=4096)])
        with patch.object(study,'rules',return_value=[rule]):
            study.check_setup(dict(prior=1),setup)
            with self.assertRaises(AssertionError):
                study.check_setup(dict(prior=2),setup)
            setup['observations'][0]['count'] = 3
            with self.assertRaises(AssertionError):
                study.check_setup(dict(prior=1),setup)


if __name__ == '__main__':
    unittest.main()
