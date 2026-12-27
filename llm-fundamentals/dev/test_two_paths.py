import itertools
import unittest
import numpy as np
import torch

import two_paths as p


class TestPaths(unittest.TestCase):
    def test_paths(self):
        cost = np.array([[1., 2.], [3., 1.], [1., 1.], [5., 2.], [4., .5]])
        for hazard in (1/256, .2):
            weight = p.filter_prior(cost, hazard)
            for n, w in enumerate(weight):
                total = [0., 0.]
                for path in itertools.product((0, 1), repeat=n+1):
                    mass = .5
                    for j in range(n):
                        mass *= 2**(-cost[j, path[j]])
                        mass *= hazard if path[j] != path[j+1] else 1-hazard
                    total[path[-1]] += mass
                self.assertAlmostEqual(w, total[1]/sum(total), places=13)
            evidence = np.exp2(-p.mix_loss(cost, weight).sum())
            self.assertAlmostEqual(evidence, sum(total[i]*2**(-cost[-1,i]) for i in (0,1)))

    def test_no_peek(self):
        cost = np.random.default_rng(99).uniform(size=(100,2))*10
        other = cost.copy()
        other[32:] = 0
        for router in (p.filter_prior, p.window_choice):
            np.testing.assert_array_equal(router(cost)[:33], router(other)[:33])
        direct = [np.argmin(cost[max(i-16,0):i].sum(0)) for i in range(len(cost))]
        np.testing.assert_array_equal(p.window_choice(cost), direct)

    def test_windows_and_labels(self):
        texts = (bytes([14])*p.SIZE, bytes([103])*p.SIZE)
        all_streams = dict(p.streams(texts))
        for key, (raw, labels) in all_streams.items():
            tokens = p.inputs(raw)
            self.assertEqual(tokens[0,0], 10)
            self.assertEqual(tokens[:, 1:].byte().numpy().tobytes(), raw)
            self.assertEqual(tokens[:, :-1].byte().numpy().tobytes(), b'\n'+raw[:-1])
            np.testing.assert_array_equal(np.frombuffer(raw, np.uint8), 14+89*labels)
            if not key.startswith('0-'):
                self.assertEqual(sum(labels.tolist()), p.SIZE)
        for scale in (32,128,512):
            np.testing.assert_array_equal(all_streams[f'{scale}-B'][1], 1-all_streams[f'{scale}-A'][1])
        np.testing.assert_array_equal(p.ages(np.array([1,1,0,0,1])), [0,1,0,1,0])

    def test_model_prefix(self):
        torch.set_num_threads(2)
        for cfg in p.FAMILIES.values():
            model = p.te.Model(*cfg).eval()
            orig = bytes(range(128))
            changed = orig[:64]+bytes(64)
            np.testing.assert_allclose(p.predict(model, orig)[:64], p.predict(model, changed)[:64])


if __name__ == '__main__':
    unittest.main()
