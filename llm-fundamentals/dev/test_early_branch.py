import os
import unittest

import numpy as np

import early_branch as eb


class EarlyTest(unittest.TestCase):
    def test_carried(self):
        rng = np.random.default_rng(564)
        for n in (2,3):
            x = rng.uniform(.01, 11., (2048, n))
            prior = rng.dirichlet(np.ones(n))
            cost, weights = eb.route(x, prior)
            ref = eb.access.two if n == 2 else eb.fork.three
            y, w = ref(x, prior)
            np.testing.assert_allclose(cost, y, atol=1e-12, rtol=0.)
            np.testing.assert_allclose(weights[:-1], w, atol=1e-12, rtol=0.)
            _, prefix = eb.route(x[:37], prior)
            later, _ = eb.route(x[37:], prefix[-1])
            np.testing.assert_array_equal(later, cost[37:])

    def test_decisions(self):
        def scores(p,c):
            return dict(all=0., without_copy=c, without_parent=p, replace_copy=c, replace_parent=p)
        self.assertEqual(eb.starts(8176), {16:'p0',80:'p64'})
        self.assertEqual(eb.starts(7152), eb.starts(8176))
        self.assertEqual(eb.decision([scores(.4, 0)], scores(0,.03)), 'release')
        self.assertEqual(eb.decision([scores(.03, 0)], scores(0,.4)), 'replace')
        self.assertEqual(eb.decision([scores(.01, 0),scores(.04, 0)], scores(0,.4)), 'keep')

    def test_parent_mass(self):
        for parent in (0, 1):
            prior = eb.fork.split_prior(.17, parent)
            weights = eb.merged(np.array(prior), parent)
            np.testing.assert_array_equal(weights, [.83,.17])

    def test_threshold_and_control(self):
        generated = [dict(all=0., without_parent=.15, replace_parent=.2)]
        incoming = dict(all=0., without_copy=.1, replace_copy=.02)
        self.assertEqual(eb.decision(generated, incoming), 'keep')
        self.assertEqual(eb.decision(generated, incoming, cutoff=.15), 'replace')
        self.assertEqual(eb.decision(generated, incoming, fixed=True), 'release')

    def test_reversal_criterion(self):
        origin = {k:2.1 for k in (*eb.shifts.OLD, 'H')}
        harmed = dict(origin, **{'old-S':3.})
        item = dict(deployed=dict(probes=harmed), points={'32':dict(action='keep')},
                    final={'return':dict(without_parent=3., all=2.)})
        case = dict(forks=dict(p0=item), initial=origin, shared=dict(probes=harmed))
        self.assertTrue(eb.primary(case))
        item['points']['32']['action'] = 'release'
        self.assertFalse(eb.primary(case))
        item['deployed']['probes'] = origin
        self.assertTrue(eb.primary(case))

    def test_guard(self):
        if not eb.torch.cuda.is_available():
            self.skipTest('needs CUDA')
        eb.te.configure()
        default = eb.Path.home()/'data/research/llm-fundamentals/exp_00064'
        path = eb.Path(os.environ.get('F96_BASE', default))/'SG-winner.pt'
        state = eb.torch.load(path, map_location='cpu', weights_only=True)
        row = eb.torch.arange(129,device='cuda')
        for parent in (0,1):
            trial = eb.forked(state, parent)
            ordinary = eb.returns.restore(state, eb.SEED)
            x, i = eb.train_copy(trial, row, parent)
            y, j = eb.tick(ordinary, row)
            self.assertEqual(i,j)
            np.testing.assert_array_equal(x[:,parent], x[:,2])
            np.testing.assert_array_equal(x[:,:2], y)
            eb.slow.compare(eb.snapshot(trial)[parent], state[parent])
            eb.slow.compare(eb.snapshot(trial)[2], eb.snapshot(ordinary)[parent])
