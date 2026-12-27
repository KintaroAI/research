import unittest
from discover_groups import Bank, compile_links, call, execute, transform

class Discover(unittest.TestCase):
    def setUp(self):
        s = ''.join(chr(65+i) for i in range(36))
        self.links = {p: [s.index(c) for c in transform(s, p, ())] for p in 'AB'}

    def test_aliases(self):
        effect = lambda x: compile_links(self.links, x)
        self.assertEqual(effect('AAB'), effect('BAA'))
        self.assertNotEqual(effect('AB'), effect('BA'))
        bank = Bank(self.links, 'Pooled')
        bank.record('AABAA', 1)
        self.assertEqual(bank.counts[(3, effect('AAB'))], [2, 4, 2])

    def test_overlaps(self):
        bank = Bank(self.links, 'Separate')
        bank.record('AAAAAA', 0)
        self.assertEqual(bank.counts['AAA'], [4, 16, 0])
        self.assertEqual(bank.selection()['winner'], 'A')
        self.assertEqual(bank.windows, 21)

    def test_zero_history(self):
        bank = Bank(self.links, 'Pairs')
        bank.record('AA', 0)
        bank.record('BA', 1)
        bank.record('AB', 0)
        self.assertEqual(bank.selection()['winner'], 'BA')
        self.assertEqual(bank.selection()['score'], 1.)
        self.assertEqual(bank.selection()['ties'], 1)

    def test_compilation(self):
        tile = '201'*12
        for path in ('BA', 'AAA', 'BAAAAB'):
            self.assertEqual(call(compile_links(self.links, path), tile),
                             execute(self.links, path, tile)[-1])
        with self.assertRaises(ValueError):
            compile_links({'C': [0]*36}, 'C')
