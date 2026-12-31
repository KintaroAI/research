"""F474. Constructed checks for chained transitions and mixed-date ranking."""
import unittest
import numpy as np

import keychain_map as m
import keychain_scores as scores


class TestCoordinates(unittest.TestCase):
    def test_known(self):
        m.controls()

    def test_decision(self):
        scores.controls()

    def test_order(self):
        rng = np.random.default_rng(108)
        x = rng.normal(size=(8, 4))
        y = rng.normal(size=(5, 4))
        z = rng.normal(size=(5, 4))
        m.near(m.apply(x, m.then(y, z)), m.apply(m.apply(x, y), z))
        self.assertFalse(np.allclose(m.then(z, y), m.then(y, z)))

    def test_bias(self):
        train = np.tile(np.arange(48).reshape(16, 3), (6, 1, 1)).astype('f2')
        train += np.arange(6)[:, None, None]*4
        _, maps = m.matrices('Shift', train)
        for target, layer in enumerate(maps):
            m.near(m.apply(train[-1], layer), train[target])

    def test_partition(self):
        query = np.ones((6, 1536, 128))
        bank = np.broadcast_to(np.arange(6)[:, None, None], (6, 2048, 128)).astype('f8')
        age = (np.arange(2048)[None]+np.arange(6)[:, None]) % 6
        for missing in (False, True):
            slots, single = m.rank(query, bank, age, missing)
            for j in (0, 1):
                start = 1024*(j ^ int(missing))
                for r in range(6):
                    target = start+np.flatnonzero(age[r, start:start+1024] == 5)[:8]
                    m.eq(slots[r, 768*j], target)
                    m.eq(single[r, 768*j], start+np.arange(8))


if __name__ == '__main__':
    unittest.main()
