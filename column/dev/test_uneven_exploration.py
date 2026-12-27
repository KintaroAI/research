import unittest
from uneven_exploration import PATHS, explore
from discover_groups import Bank


class Schedule(unittest.TestCase):
    def test_path_space(self):
        self.assertEqual(len(set(PATHS)), 64)
        self.assertEqual((PATHS[0], PATHS[1], PATHS[-1]), ('AAAAAA','AAAAAB','BBBBBB'))

    def test_causal_prefix(self):
        self.assertEqual(explore(0, 64), explore(0, 1280)[:64])
        self.assertNotEqual(explore(0, 64), explore(1, 64))

    def test_duplicate_trials(self):
        bank = Bank({}, 'Separate')
        for path, bit in [('AB', 1), ('AB', 1), ('BA', 0)]:
            bank.record(path, bit)
        self.assertEqual(bank.counts['AB'], [2, 2, 2])
        self.assertEqual(bank.selection()['winner'], 'AB')
        self.assertEqual(bank.selection()['score'], 1.)
