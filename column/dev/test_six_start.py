"""C72. Ensure no full bank appears even during initialization or replacement."""
import gc
from itertools import combinations
from sys import getsizeof
import unittest
from unittest.mock import patch
import weakref

import six_start as run


class SixStarts(unittest.TestCase):
    def setUp(self):
        self.assertEqual(run.Cell.live, 0)
        run.Cell.created = run.Cell.peak = 0

    def test_pair_ids(self):
        for k, pair in enumerate(combinations(range(24), 2)):
            self.assertEqual(run.pair_id(*pair), k)

    def test_six_without_full_constructor_or_inverse_table(self):
        with patch.object(run.base.Contest, '__init__', side_effect=AssertionError), \
             patch.object(run.base, 'INDEX', None):
            net = run.Bank([0, 1, 2, 3])
            self.assertEqual(run.Cell.created, 6)
            old = [weakref.ref(v) for v in net.cells.values()]
            net.predict([0]*24, 2)
            net.feedback(True)
            net.reopen([4, 5, 6, 7])
            self.assertTrue(all(ref() is None for ref in old))
            self.assertEqual((run.Cell.live, run.Cell.created, run.Cell.peak), (6, 12, 6))
            net.reopen([0, 1, 2, 3])
            self.assertTrue(all(c.seen == 0 for c in net.cells.values()))
            self.assertEqual(run.Cell.peak, 6)

    def test_shared_pair_and_resident_size(self):
        bank = run.Bank([0, 1, 2, 3])
        bank.predict([0]*24, 2)
        bank.feedback(True)
        bank.reopen([0, 1, 4, 5])
        self.assertEqual((run.Cell.created, bank.cells[0].seen), (11, 1))
        self.assertEqual(set(bank.keys), set(bank.cells))
        selector = run.base.Sorter()
        before = run.resident(bank, selector)
        bank.predict([1]*24, 2)
        size = run.resident(bank, selector)
        self.assertGreater(size, before)
        # Independently traverse actual object references, omitting class definitions.
        seen, todo, total = set(), [bank, selector], 0
        while todo:
            v = todo.pop()
            if id(v) in seen or isinstance(v, type):
                continue
            seen.add(id(v))
            total += getsizeof(v)
            todo.extend(gc.get_referents(v))
            if isinstance(v, dict):
                todo.extend(v.keys())
        self.assertEqual(size, total)

    def test_duplicate_alarms_do_not_clear_later_evidence(self):
        bank = run.Bank([0, 1, 2, 3])
        lead = bank.cells[bank.lead]
        for i in range(31):
            lead.teach(i % 4, int(i % 4 in (1, 2)))
        self.assertFalse(bank.contradiction())
        lead.teach(3, 0)
        self.assertTrue(bank.contradiction())
        self.assertFalse(bank.contradiction())

    def test_matched_checks_and_first_selection(self):
        fixed = [list(range(4)) for _ in range(8)]
        rows = [([i % 2]*24, [i % 2]*8) for i in range(1024)]
        full, _ = run.train('Support', rows, fixed)
        self.assertEqual(full, run.c70.train('Support', rows)[0])
        small, use = run.train('Six', rows, fixed)
        unchanged, count = run.train('Fixed', rows, fixed)
        self.assertEqual(use['peak'], 48)
        self.assertEqual(count['created'], 48)
        self.assertEqual(unchanged['trace'], small['trace'])
        self.assertEqual(full['stages']['128']['links'], small['stages']['128']['links'])
        self.assertEqual(small['budget']['calls'], full['budget']['calls'])
        self.assertEqual(use['history_time'], 48*1024)
        self.assertEqual(run.Cell.live, 0)


if __name__ == '__main__':
    unittest.main()
