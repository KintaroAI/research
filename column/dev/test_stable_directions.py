"""Unit checks for temporal pair directions and local eligibility."""

import unittest
from itertools import combinations

import stable_directions as sd
from trace_saturation import Selector


class DirectionTests(unittest.TestCase):
    def test_all_inputs_symmetric(self):
        self.assertEqual(len(set(sd.TEXTURES.values())), 6)
        self.assertEqual(len(sd.CASES), 72)
        for c in sd.CASES:
            for f in sd.FAMILIES:
                ab, ba = [sd.sequence(c, f, r) for r in sd.RULES]
                self.assertEqual(sorted(ab), sorted(ba))
                self.assertEqual(ab[0], '.')
                self.assertEqual(ab[-1], '.')
                decoy = c[-1]
                self.assertEqual(ab.index(decoy), ba.index(decoy))
                self.assertEqual(ab.count('.'), sum(c[0]))
                self.assertEqual(ba.count('.'), sum(c[0]))

    def test_orders_and_ties(self):
        model = sd.DirectionSelector('stable')
        for text in ('AABB', 'BBAA', 'ABBA', 'BABA', 'AAABBA', 'ABBAAA', 'AA', 'AA...BF'):
            x = sd.pixels(text)
            actual = model.features(x)
            for a, b in combinations(sorted(set(x)), 2):
                pairs = list(combinations(x, 2))
                margin = pairs.count((a,b)) - pairs.count((b,a))
                self.assertEqual(actual[a,b], (margin > 0) - (margin < 0))

    def test_old_controls_unchanged(self):
        for mode in ('counts', 'presence'):
            model = sd.DirectionSelector(mode)
            control = Selector(mode == 'presence')
            for text, rule in sd.demonstrations('exception', sd.RULES):
                cue = sd.pixels(text)
                self.assertEqual(model.select(cue), control.select(cue))
                args = (cue, sd.LESSON, sd.target(sd.LESSON, rule))
                self.assertEqual(model.update(*args), control.update(*args))
                self.assertEqual([b.state() for b in model.branches], [b.state() for b in control.branches])

    def test_unanimity_requires_evidence_in_both_branches(self):
        model = sd.DirectionSelector('stable')
        def teach(text, rule):
            model.update(sd.pixels(text), sd.LESSON, sd.target(sd.LESSON, rule))
        teach('AB', 'XOR')
        self.assertFalse(model.reliable())
        teach('BA', 'XNOR')
        self.assertEqual(len(model.reliable()), 1)
        self.assertEqual(model.select(sd.pixels('BA')), 1)
        teach('ABBA', 'XOR')  # zero margin breaks unanimity
        self.assertFalse(model.reliable())
        self.assertEqual(model.select(sd.pixels('BA')), 0)

    def test_permuting_the_texture_dictionary_preserves_routes(self):
        learners = [sd.DirectionSelector('stable') for _ in range(2)]
        textures = list(sd.TEXTURES.values())
        perm = dict(zip(textures, textures[3:] + textures[:3]))
        for text, r in sd.demonstrations('exception', sd.RULES[::-1]):
            x = sd.pixels(text)
            y = tuple(map(perm.get, x))
            self.assertEqual(learners[0].select(x), learners[1].select(y))
            for learner, signal in zip(learners, [x, y]):
                learner.update(signal, sd.LESSON, sd.target(sd.LESSON, r))
        for case in sd.CASES:
            x = sd.pixels(sd.sequence(case, 'repeat', 'XOR'))
            y = tuple(map(perm.get, x))
            self.assertEqual(learners[0].select(x), learners[1].select(y))


if __name__ == '__main__':
    unittest.main()
