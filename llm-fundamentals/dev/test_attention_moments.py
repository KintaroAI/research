"""F209. Source-free synthetic CPU tests."""
import unittest
from unittest.mock import patch

import numpy as np

import attention_moments as m
import attention_moments_study as s
import attention_moments_verify as v


def sample(n,seed=209):
    return np.random.default_rng(seed).standard_normal((128*n,3,64),dtype=np.float32)


class MomentTests(unittest.TestCase):
    def test_admission(self):
        x = s.synthetic()
        self.assertLess(x['audit'],1e-10)
        self.assertAlmostEqual(x['signal'],.4)
        self.assertGreater(x['overshoot'],1.)
        self.assertEqual(x['suffix'],0.)

    def test_alternating_exact_algebra(self):
        for t in (.25,1.,4.,8.):
            z = s.alternating(t)
            self.assertAlmostEqual(m.replay(z,'Moment1')['out'][-1,1],t/(2.+.5*t*t))
            self.assertAlmostEqual(m.replay(z,'Linear')['out'][-1,1],t/2.)
            self.assertAlmostEqual(m.replay(z,'Reverse')['out'][-1,1],-t/(2.+.5*t*t))
            self.assertAlmostEqual(m.replay(z,'MassOnly')['out'][-1,1],0.)

    def test_correct_local_derivative(self):
        # Zero group means. The first nonzero response is a covariance term.
        z = s.alternating(3.)
        delta = 1./2048.
        dense,approx,base = [],[],[]
        for t in (delta,-delta):
            z[-1,0,0] = 8.*t
            dense.append(s.old.reference(z)[-1,1])
            approx.append(m.replay(z,'Moment1')['out'][-1,1])
            base.append(m.replay(z,'Time16')['out'][-1,1])
        slope = lambda a:(a[0]-a[1])/(2*delta)
        self.assertAlmostEqual(slope(approx),slope(dense),places=5)
        self.assertGreater(slope(dense),1.)
        self.assertEqual(slope(base),0.)

    def test_second_axis(self):
        z = s.alternating(1.)
        z[:128,0,0] = 5.
        z[:128,0,1] = np.tile([2.,-2.],64)
        z[:,1] = np.roll(z[:,1],1,axis=1)
        z[-1,0] = np.roll(z[-1,0],1)
        self.assertAlmostEqual(m.replay(z,'Moment1')['out'][-1,1],0.)
        self.assertAlmostEqual(m.replay(z,'Moment2')['out'][-1,1],.4)

    def test_current_and_previous_query(self):
        z = s.alternating(1.)
        z[-129,0] *= -1
        self.assertAlmostEqual(m.replay(z,'Previous')['out'][-1,1],-.4)
        self.assertAlmostEqual(m.replay(z,'Moment1')['out'][-1,1],.4)

    def test_f203_and_unit_groups(self):
        z = sample(13)
        y = m.replay(z,'Time16')['out']
        np.testing.assert_allclose(y,s.old.a.replay(z,'Drop')['out'],atol=1e-12,rtol=0.)
        np.testing.assert_allclose(m.replay(z,'Time128')['out'][:3],s.old.reference(z)[:3],
                                   atol=1e-12,rtol=0.)

    def test_orthogonal_and_equal_keys(self):
        z = sample(9)
        z[:,1] = z[0,1].copy()
        exact = s.old.reference(z)
        for arm in m.ARMS:
            np.testing.assert_allclose(m.replay(z,arm)['out'],exact,atol=1e-11,rtol=0.)
        z = sample(8)
        z[:128,0] = 0.
        z[127::128,0,0] = 0.
        np.testing.assert_allclose(m.replay(z,'Moment1')['out'],m.replay(z,'Time16')['out'],
                                   atol=1e-12,rtol=0.)

    def test_boundaries_and_degenerate_calibration(self):
        for n in (1,3,18):
            z = sample(n)
            z[:128,0] = 0.
            data = {arm:m.replay(z,arm,2) for arm in m.ARMS}
            self.assertLess(v.audit(z,2,data,m.count),1e-10)
            self.assertEqual(data['Moment2']['events'][-1,-1],2)

    def test_rejects_stale_or_invalid_data(self):
        with self.assertRaises(ValueError):
            m.Reader('Bad')
        with self.assertRaises(ValueError):
            m.replay(sample(1)[:-1],'Time16')
        with self.assertRaises(ValueError):
            m.Reader('Moment1').arrive(sample(1)[:,1:])
        z = sample(2)
        reader = m.Reader('Moment1')
        reader.arrive(z[:128,1:],z[:128,0])
        with self.assertRaises(ValueError):
            reader.arrive(z[128:,1:],z[128:,0])
        rule = dict(metric='max',group='suffix',op='<=',limit=1e-10,min_count=12)
        gate = dict(prior=1,observations=[dict(rule,count=12,value=0.)])
        with patch.object(s,'gates',return_value=[rule]):
            s.validate({'prior':1},gate)
            with self.assertRaises(AssertionError):
                s.validate({'prior':2},gate)

    def test_exact_charges_and_storage(self):
        z = sample(64)
        data = {arm:m.replay(z,arm) for arm in m.ARMS}
        for arm,r in data.items():
            trace = r['events']
            last = trace[-1]
            build,read = v.arithmetic(arm,64,0)
            self.assertEqual(m.count(arm,last)['total'],build+read)
            self.assertEqual(last[m.I['peak']],v.expected(arm,64,0)[-1,m.I['peak']])
        for rank,t in ((1,'Time64'),(2,'Time128')):
            k = f'Moment{rank}'
            cost = lambda arm:m.count(arm,data[arm]['events'][-1])['total']
            self.assertLess(cost(k),cost(t))
        data['Moment1']['events'][-1,m.I['peak']] += 1
        with self.assertRaises(AssertionError):
            v.audit(z,0,data,m.count)

    def test_aggregate_recomputation(self):
        z = sample(64,41)
        truth = np.repeat(s.old.reference(z)[None],16,axis=0)
        data = {}
        for arm in m.ARMS:
            for k,x in m.replay(z,arm).items():
                data[arm+'_'+k] = np.repeat(x[None],16,axis=0)
        energy = np.square(z[127::128,0].astype(float)/8).sum(1)
        data['energy'] = np.repeat(energy[None],16,axis=0)
        report = s.compare(data,truth)
        v.primary(report,data,truth)
        self.assertEqual(report['late_n'],528)


if __name__ == '__main__':
    unittest.main()
