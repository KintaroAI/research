import copy
from math import comb
import unittest

import learned_neighbors as ln


class WiringTests(unittest.TestCase):
    def test_background_removes_shared_rhythm(self):
        s = ln.Sorter()
        for bit in [1, 0]*32:
            s.observe([bit]*ln.WIDTH, bit, ln.WIDTH*bit)
        self.assertEqual(s.order()['Adjusted'], [0]*ln.WIDTH)
        self.assertEqual(s.order()['Raw'], [16]*ln.WIDTH)

    def test_population_excludes_sender(self):
        s = ln.Sorter()
        x = [0]*12 + [1]*12
        s.observe(x, 1, 12)
        self.assertEqual(s.bins[0][1][1], 1)
        self.assertEqual(s.bins[23][0][3], 1)

    def test_useful_conditional_sender(self):
        s = ln.Sorter()
        for phase in (0, 1):
            for value in (0, 1):
                row = [value] + [phase]*23
                s.observe(row, value, sum(row))
        self.assertEqual(s.order()['Adjusted'], [1]+[0]*23)

    def test_competition_limits_and_challenges(self):
        c = ln.Contest()
        x = [0]*ln.WIDTH
        p, r = c.predict(x, 2)
        self.assertEqual((p, r), (0, [[0, 1], '....', 0, 0]))
        with self.assertRaises(ValueError):
            c.predict(x, 2)
        c.feedback(0)
        self.assertEqual(c.state(), [0, '1...', False, 1])
        self.assertTrue(all(c.cells[i].seen == int(i < 2) for i in c.cells))
        c.connect(list(range(6)))
        self.assertEqual(len(c.cells), comb(6, 2))
        p, r = c.predict(x, 2)
        self.assertEqual(p, 1)
        self.assertEqual(r[0], [0, 2])

    def test_steady_demotion_and_forced_vote(self):
        c = ln.Contest()
        c.connect([0, 1, 2])
        for t in range(12):
            guess, r = c.predict([0]*ln.WIDTH, 3)
            c.feedback(guess == t%2)
        self.assertTrue(all(cell.retired for cell in c.cells.values()))
        self.assertEqual(c.predict([0]*ln.WIDTH, 2)[0], 0)

    def test_frozen(self):
        c = ln.Contest()
        state = c.state()
        before = copy.deepcopy(state)
        self.assertEqual(ln.answers([0]*ln.WIDTH, 1, state), (1, 1, 1, 1, 0, 0))
        self.assertEqual(before, state)
        self.assertEqual(state, c.state())

    def test_decisions(self):
        self.assertEqual(ln.answers([0]*ln.WIDTH, 1, [0,'1...',1,0]), (0,0,1,1,0,1))
        self.assertEqual(ln.answers([0]*ln.WIDTH, 1, [0,'....',0,1]), (1,1,1,0,1,0))

    def test_interventions(self):
        rows = [list(ln.stream(3201, list(range(24)), hidden, (copy, False)))
                for copy, hidden in [(True, False), (False, False), (True, True)]]
        self.assertTrue(any(a[1] != c[1] for a, c in zip(rows[0], rows[2])))
        self.assertTrue(any(a[0] != b[0] for a, b in zip(rows[0], rows[1])))
        for a, b, c in zip(*rows):
            self.assertEqual(a[0], c[0])
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[0][:8], a[0][8:16])
            self.assertEqual(a[0][:8]+a[0][16:], b[0][:8]+b[0][16:])

    def test_invariant_degree(self):
        scores = [dict(Adjusted=[0]*i+[1]*6+[0]*(18-i)) for i in range(ln.N)]
        config = ln.setup(3201)
        a = ln.links("Adjusted", config, scores)
        b = ln.links("Shuffled", config, scores)
        self.assertEqual(sorted(a), sorted(b))
        self.assertTrue(all(x != y for x, y in zip(a, b)))


if __name__ == '__main__':
    unittest.main()
