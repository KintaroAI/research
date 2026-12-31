"""F524. Synthetic controls for forecast timing, fit targets and decision boundaries."""
import unittest
import torch
import numpy as np
import recsa_utility_model as learner
import recsa_utility_score as score

close = np.testing.assert_allclose


class Controls(unittest.TestCase):
    def test_issuance(self):
        rng = np.random.default_rng(524)
        p = rng.uniform(.1, .8, size=(8, 3, 32))
        cost = -np.log2(p)
        w = rng.dirichlet(np.ones(3), len(p))
        issued = learner.issued(w, cost)
        close(issued[:, 0], -np.log2((p[:, :, 0]*w).sum(1)))
        close(issued.sum(1), -np.log2((p.prod(2)*w).sum(1)))
        changed = cost.copy()
        changed[:, :, 17:] += 3.
        np.testing.assert_array_equal(issued[:, :17], learner.issued(w, changed)[:, :17])
        loss = learner.objective('Utility', torch.tensor(w), torch.tensor(cost))
        close(loss, (issued.sum(1)-cost[:, 0].sum(1)).mean()*np.log(2.))
        target = np.arange(8) % 3
        ce = learner.objective('Identity', torch.tensor(w), torch.tensor(target))
        close(ce, -np.log(w[np.arange(8), target]).mean())

    def test_symmetry(self):
        a, b = learner.start(), learner.start()
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        rng = np.random.default_rng(524)
        v, r, k = [rng.random(shape) for shape in ((32, 2, 96), (32, 64), (32, 2))]
        first = learner.features(v, r, k)
        other = learner.features(v[:, ::-1], r, k[:, ::-1])
        np.testing.assert_array_equal(first[:, ::-1], other)
        weights = learner.predict(a, torch.tensor(first))
        close(weights, learner.predict(b, torch.tensor(other))[:, [0, 2, 1]])
        close(weights.sum(1), 1.)
        self.assertTrue((weights[:, 0] >= .25).all())

    def test_null(self):
        rank = np.arange(8) % 2
        w = np.repeat([[.5, .3, .2]], 8, 0)
        p = learner.policies(rank, rank > 0, w, w)
        close(p['One'][:, 1], .5)
        close(p['Exchange'][:, 1], .2)
        close(p['Soft'][:, 0], np.where(rank > 0, .25, .9375))
        rng = np.random.default_rng(524)
        z = rng.random((8, 3, 32))*10
        for key, gain in score.evaluate(p, z).items():
            self.assertTrue((gain.sum(1) >= -2.-1.e-10).all(), key)
        close(score.evaluate(p, z)['Recent'], 0.)

    def test_decision(self):
        good = [[.001, .0001, .0015]]*4
        self.assertEqual(score.decision(good), 'success')
        for i, v in enumerate([.00099, 0, -.0001, .005]):
            bad = good.copy()
            bad[i] = [v]*3
            self.assertEqual(score.decision(bad), 'negative')
        self.assertEqual(score.decision(good[:3]+[[.004, .001, .005]]), 'inconclusive')
        self.assertEqual(score.attribution([.001, 0, .003]), 'inconclusive')
        self.assertEqual(score.attribution([0, -.1, .1]), 'negative')


def checks():
    for test in unittest.defaultTestLoader.loadTestsFromTestCase(Controls):
        test.debug()


if __name__ == '__main__':
    unittest.main()
