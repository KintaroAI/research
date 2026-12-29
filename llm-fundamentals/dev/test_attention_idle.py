"""F203. Synthetic CPU tests only. No capture, model or live evaluation needed."""
import unittest
from unittest.mock import patch

import numpy as np

import attention_idle as a
import attention_idle_study as study
import attention_idle_verify as v


def sample(packets, seed=203):
    return np.random.default_rng(seed).standard_normal((packets*128, 3, 64), dtype=np.float32)


class TestIdle(unittest.TestCase):
    def test_rare_key_and_full_schedules(self):
        rescue, error, coverage = study.synthetic()
        self.assertGreater(rescue, .9)
        self.assertLess(error, 1e-10)
        self.assertGreaterEqual(coverage, 6)

    def test_ties_keep_first_paired_value(self):
        # All keys are identical. Winners in the parent must be 0,32,...,224.
        p = np.zeros((4*128, 2, 64), dtype=np.float32)
        p[:, 1, 0] = np.arange(len(p))
        s = a.Stream('Immediate')
        for x in p.reshape(-1, 128, 2, 64):
            s.arrive(x)
            s.serve(1)
        winner = s.refined[0][1][1, :, 1, 0]
        np.testing.assert_array_equal(winner, np.arange(0, 256, 32))
        self.assertAlmostEqual(s.read(np.zeros(64))[0], 255.5)

    def test_all_positions_vote_once(self):
        z = sample(21)
        z[:, 0] = 0
        truth = study.reference(z)
        for arm in a.ARMS:
            r = a.replay(z, arm)
            np.testing.assert_allclose(r['out'], truth, atol=1e-12, rtol=0.)
            np.testing.assert_allclose(r['final'], truth[-1], atol=1e-12, rtol=0.)

    def test_causality_under_changed_future(self):
        z = sample(18)
        y = z.copy()
        y[9*128:] *= -7.
        for arm in a.ARMS:
            clean, changed = (a.replay(x, arm)['out'] for x in (z,y))
            np.testing.assert_array_equal(clean[:9], changed[:9])
            self.assertGreater(abs(clean[9:]-changed[9:]).max(), .1)

    def test_archive_and_release(self):
        z = sample(4)
        for arm in a.ARMS:
            s = a.Stream(arm)
            for x in z.reshape(-1,128,3,64):
                s.arrive(x[:,1:])
            if arm not in ('Drop','Never'):
                s.serve(2)
            self.assertTrue(all(q.flags.owndata for q in s.raw.values()))
            if arm in ('Never','Archive'):
                y = s.read(z[-1,0], dense=True)
                np.testing.assert_allclose(y, study.reference(z)[-1], atol=1e-12, rtol=0.)
            else:
                with self.assertRaises(ValueError):
                    s.read(z[-1,0], dense=True)
            self.assertEqual(s.live, s.workspace + sum(q.nbytes for q in s.raw.values()) +
                             sum(x.nbytes for _,x in s.coarse+s.refined))

    def test_partial_burst_audit_and_corruption(self):
        z = sample(23)
        r = {arm:a.replay(z, arm) for arm in a.ARMS}
        truth = study.reference(z)
        self.assertLess(v.audit(z, r, truth, a.work), 1e-10)
        r['Idle']['events'][0, a.I['peak_bytes']] += 1
        with self.assertRaises(AssertionError):
            v.audit(z, r, truth, a.work)
        r['Idle']['events'][0, a.I['peak_bytes']] -= 1
        r['Never']['out'][-1,0] += .1
        self.assertGreater(v.audit(z, r, truth, a.work), .09)

    def test_score_work_and_deadlines(self):
        z = sample(64, 7)
        data = {'truth': np.repeat(study.reference(z)[None], 16, axis=0)}
        for arm in a.ARMS:
            for k, x in a.replay(z, arm).items():
                data[arm+'_'+k] = np.repeat(x[None], 16, axis=0)
        stats = study.compare(data)
        v.primary(data, stats)
        q = {k:r['accounting'] for k,r in stats['arms'].items()}
        self.assertEqual(q['Overload']['queue_after_gaps'], list(range(0,16,2)))
        self.assertEqual(q['Overload']['queue_end'], 0)
        self.assertEqual(q['Never']['queue_end'], 62)
        self.assertEqual(q['Archive']['retry_slots'], 8192)
        self.assertEqual(q['Idle']['queue_peak'], 8)
        self.assertEqual(q['Idle']['peak_age'], 7)
        self.assertEqual(q['Immediate']['units']['matched'], q['Overload']['units']['matched'])
        self.assertEqual(q['Archive']['units']['all']-q['Idle']['units']['all'], 2126080)
        self.assertLess(q['Drop']['peak_bytes'], q['Never']['peak_bytes'])
        self.assertGreater(stats['optimistic_direct_saved'], 0.)

    def test_setup_rejects_stale_and_failed_controls(self):
        rule = dict(metric='max', group='native', limit=1e-5, op='<=', min_count=4096)
        setup = dict(prior=1, observations=[dict(rule, value=1e-6, count=4096)])
        with patch.object(study, 'rules', return_value=[rule]):
            study.check_setup(dict(prior=1), setup)
            with self.assertRaises(AssertionError):
                study.check_setup(dict(prior=2), setup)
            setup['observations'][0]['value'] = .1
            with self.assertRaises(AssertionError):
                study.check_setup(dict(prior=1), setup)

    def test_boundary_inputs(self):
        with self.assertRaises(ValueError):
            a.replay(sample(1)[:-1], 'Idle')
        with self.assertRaises(ValueError):
            a.Stream('Unknown')
        with self.assertRaises(ValueError):
            a.Stream('Drop').serve(1)
        with self.assertRaises(ValueError):
            a.Stream('Idle').read(np.zeros(64))
        z = sample(1)
        r = {arm:a.replay(z,arm) for arm in a.ARMS}
        self.assertLess(v.audit(z, r, study.reference(z), a.work), 1e-10)


if __name__ == '__main__':
    unittest.main()
