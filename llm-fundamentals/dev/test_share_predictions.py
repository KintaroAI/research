import itertools
import unittest

import numpy as np

import share_predictions as s


class Sharing(unittest.TestCase):
    def test_minimum_and_earliest(self):
        for length in range(1, 5):
            for old in itertools.combinations(range(1, 10), length):
                slots = [2, 5, 7, 9]
                def cost(choice):
                    return sum(abs(a-b) for a,b in zip(old, choice))
                want = min(itertools.combinations(slots, length), key=cost)
                np.testing.assert_array_equal(s.nearest(old, slots), want)
        with self.assertRaises(ValueError):
            s.nearest([2, 5, 9], [2, 3])

    def test_fixed_endpoints(self):
        # Shapes include the short two-character visit in the F00050 tail.
        data = {'S': b'abcd ef '*1535+b'abcdefgh', 'G': b'x y '*3071+b'past'}
        for key in s.MIXED:
            previous = None
            for words in (False, True):
                plan = s.schedule(data, key, words)
                raw, labels, cuts = s.stream(data, plan, words)
                for i,k in enumerate('SG'):
                    self.assertEqual(np.frombuffer(raw, np.uint8)[labels == i].tobytes(), data[k])
                if words:
                    self.assertTrue(all(raw[j-1] == 32 for j in cuts[:-1]))
                    self.assertNotEqual(raw[cuts[-1]-1], 32)
                    self.assertNotIn(b'  ', raw)
                    np.testing.assert_array_equal(previous, plan['roles'])
                else:
                    previous = plan['roles']

    def test_mix_scores_and_prior(self):
        t = np.arange(1, 101, dtype=float)/10
        j = np.full(len(t), 3.)
        a = s.mix(t, j)
        self.assertAlmostEqual(a['prior'][0], .5)
        np.testing.assert_allclose(a['Quarter'], -np.log2(.75*np.exp2(-t)+.25*np.exp2(-j)))
        np.testing.assert_allclose(a['Half'], -np.log2(.5*np.exp2(-t)+.5*np.exp2(-j)))
        t[50:] = .2
        b = s.mix(t, j)
        np.testing.assert_array_equal(a['prior'][:51], b['prior'][:51])
        np.testing.assert_array_equal(a['Filter'][:50], b['Filter'][:50])

    def test_stop(self):
        original = {'primary-512-'+k: {'all': {'gain': -.02}} for k in 'SG'}
        self.assertFalse(s.stop_before_words(original))
        for k in 'SG':
            original['primary-512-'+k]['all']['gain'] = -.021
        self.assertTrue(s.stop_before_words(original))

    def test_every_gate(self):
        words = {n+'-'+k: {g: dict(gain=.02 if g=='all' and '512' in k else -.02)
                            for g in ('all', 'S', 'G')} for n in s.SETS for k in s.MIXED}
        self.assertTrue(s.decision(words)['passed'])
        for key, case in words.items():
            for subset in case:
                case[subset]['gain'] -= .001
                self.assertEqual(len(s.decision(words)['failures']), 1)
                case[subset]['gain'] += .001


if __name__ == '__main__':
    unittest.main()
