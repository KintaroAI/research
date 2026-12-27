import unittest

import cue_branches as c


class LocalTests(unittest.TestCase):
    def test_delay_and_recency(self):
        for order in ("AB", "BA"):
            for gap in (0, 6, 9, 32):
                train = c.markers(order, gap)
                self.assertEqual(c.key(train), order)
                self.assertEqual(train[-4:], c.markers(order[::-1], gap)[-4:])
        for invalid in ("", "A...", "ABBA", "..AA...", ".AX.B"):
            with self.assertRaises(ValueError):
                c.key(invalid)

    def test_frozen_unknown_cue_cannot_recruit(self):
        router = c.Router()
        with self.assertRaises(KeyError):
            router.forecast(".A.B....", (0,)*9, "real", "activity")
        with self.assertRaises(ValueError):
            router.forecast(".A.B....", (0,)*11, "real", "constant")
        self.assertFalse(router.branches)

    def test_training_rejects_hidden_coordinates(self):
        stream, perm, _ = c.block(0, 1, "AB", False)
        cues, x, y = stream[0]
        stream[0] = (cues, (*x, 0, 1), y)
        with self.assertRaises(ValueError):
            c.Router().learn(stream, perm)

    def test_background_excludes_both(self):
        for a, b in c.PAIRS:
            for n in (3, 4):
                for bit in (0, 1):
                    x = [int(i < n) for i in range(7)]
                    x.insert(a, bit)
                    x.insert(b, bit)
                    self.assertEqual(c.activity(x, (a, b)), n == 4)

    def test_private_votes_and_ties(self):
        left, right = c.Receiver(), c.Receiver()
        left.update(1, 0, 0)
        left.update(1, 1, 1)
        self.assertEqual(left.predict(1), 0)
        left.update(2, 1, 1)
        self.assertEqual(left.predict(1), 1)
        self.assertEqual(right.predict(1), 0)
        with self.assertRaises(ValueError):
            left.predict((1, 0))

    def test_messages_are_learned_and_frozen(self):
        pair = c.Candidate((0, 2))
        for a, b in ((1, 1), (0, 0), (1, 0), (0, 1)):
            pair.observe((a, 0, b, 0, 0, 0, 0, 0, 0), a & b, True)
        frozen = pair.freeze()
        self.assertEqual(frozen["symbols"], [1, 3, 2, 0])
        self.assertEqual(frozen["table"], [1, 0, 0, 0])
        visible = (1, 1, 1, 1, 1, 1, 1, 1, 1)
        pair.observe(visible, 0, False)
        self.assertEqual(pair.freeze(), frozen)
        self.assertEqual(c.predict(frozen, visible), 1)
        self.assertEqual(c.predict(frozen, (1, 0, 1, 0, 0, 0, 0, 0, 0)), 1)

    def test_credit_ranking_and_thresholds(self):
        rewards = ["0"*128]*36
        rewards[17] = rewards[5] = "1"*128
        self.assertEqual(c.ranking(rewards), [5, 17])
        rewards[4] = "x"*128
        with self.assertRaises(ValueError):
            c.ranking(rewards)
        self.assertEqual(c.decisions(20, 16, 16), dict(constant=True, activity=True))
        self.assertEqual(c.decisions(20, 16, 17), dict(constant=True, activity=False))
        self.assertEqual(c.decisions(20, 17, 14), dict(constant=False, activity=False))

    def test_matched_trials(self):
        ab, permutation, audit = c.block(0, 0, "AB", False)
        ba, perm2, scenes = c.block(0, 0, "BA", True)
        self.assertEqual((permutation, audit), (perm2, scenes))
        self.assertEqual([r[1] for r in ab], [r[1] for r in ba])
        self.assertTrue(all(len(row[1]) == 9 for row in ba))
        for a, b, record in zip(ab, ba, audit):
            bits = tuple(map(int, record[2:]))
            self.assertEqual(a[2], bits[1]*bits[4])
            self.assertEqual(b[2], 1-bits[9]*bits[10])
