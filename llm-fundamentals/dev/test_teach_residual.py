from copy import deepcopy
import unittest

import numpy as np
import torch

import teach_residual as t
import teach_score as q


class Allocation(unittest.TestCase):
    def test_forecast_choice(self):
        loss = np.ones((128,2))*t.LOG
        self.assertEqual(t.choose('Winner', loss, 1., None), 0)
        loss[0,0] = 9
        self.assertEqual(t.choose('Winner', loss, 1., None), 1)
        self.assertEqual(t.choose('Hard', loss, 1.05, None), 0)
        loss[-1,0] = 8
        self.assertEqual(t.choose('Hard', loss, 1.05, None), 1)
        self.assertEqual(t.choose('Lag', loss, 1.05, 0), 0)
        self.assertEqual(t.choose('Lag', loss, 1.05, 1), 1)
        self.assertEqual(t.choose('Single', loss[:,:1], 1.05, None), 0)

    def test_schedule(self):
        x = t.mask()
        self.assertEqual(int(x.sum()), 2048)
        self.assertFalse(x[t.MIXED:].any())
        self.assertEqual(len(x), t.STEPS)
        self.assertTrue(np.any(x[1:] & x[:-1]))
        np.testing.assert_array_equal(t.mask(), x)

    def test_exact_boundaries(self):
        self.assertEqual(t.CHECKS, (0, 256, 2048, 8192, 12288))
        self.assertEqual(len(set(t.fragments(bytes(range(129))))), 82)
        self.assertEqual(list(t.fragments(bytes(range(129))))[-1], bytes(range(81, 129)))

    @staticmethod
    def sample():
        net = t.te.Model(200, 0, 2701)
        opt = t.slow_optimizer(net)
        row = torch.randint(97, 123, (129,))
        one = ([net], [opt], [0])
        t.step(one, row, 'Single', 1, 0)
        return t.model_state(*one), row

    def test_inheritance_and_chosen_update(self):
        start, row = self.sample()
        s0 = t.fingerprint(start)
        for arm, active in [('Hard', 1), ('Winner', 0), ('Lag', 1)]:
            model = t.restore(start, 2)
            reference = t.probe(model[0], row[None])[0]
            losses, k = t.step(model, row, arm, 0, 1)
            np.testing.assert_array_equal(losses, reference)
            self.assertEqual(k, active)
            rolled = t.fingerprint(t.model_state(*model))
            self.assertNotEqual(rolled['models'][active], s0['models'][0])
            self.assertNotEqual(rolled['optimizers'][active], s0['optimizers'][0])
            for field in rolled:
                self.assertEqual(rolled[field][1-active], s0[field][0])
            self.assertEqual(s0, t.fingerprint(start))

    def test_mixture(self):
        cols = np.zeros((3, 128, 2))
        cols[:,:,1] = 10
        result = q.scores(cols, {'all':slice(None)})['all']
        self.assertAlmostEqual(result['pair'], 1/96, places=12)
        self.assertIsNone(result['second'])
        steady = np.ones((3,128,1))*t.LOG
        single = q.scores(steady, {'a':slice(2)}, np.array([0,0,1]))['a']
        self.assertAlmostEqual(single['pair'], 1.)
        self.assertIsNone(single['extra'])
        self.assertEqual(single['second'], 0)

    def test_uses_whole_history(self):
        x = np.zeros((1,128,2))
        x[0,32:80,0], x[0,80:,1] = 1., 1.
        item = q.scores(x, {'all':slice(None)})['all']
        self.assertAlmostEqual(item['pair'], .5/t.LOG)
        self.assertEqual(item['core'], item['extra'])

    def test_preference_requires_gain(self):
        block = lambda a: {'ordinary':dict(pair=1.), 'reversed':dict(pair=a)}
        x = dict(online={k:dict(pair=1.) for k in ('mix','ordinary','reversed','return')},
                 probes={'0':block(2.),'8192':block(1.),'12288':block(1.)})
        arms = {k:deepcopy(x) for k in t.ARMS}
        self.assertTrue(q.gates(arms)['passed'])
        self.assertFalse(q.gates(arms)['prefer'])
        arms['Winner']['online']['reversed']['pair'] += .5
        self.assertTrue(q.gates(arms)['prefer'])
        arms['Hard']['probes']['12288']['reversed']['pair'] += .04
        self.assertFalse(q.gates(arms)['prefer'])
