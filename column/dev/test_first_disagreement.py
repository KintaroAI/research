"""C78 fixtures. No experimental histories."""
from types import SimpleNamespace
import unittest

import first_disagreement as run


def sample():
    cells = {}
    for i, copies in enumerate([8, 19, 3, 1, 2, 13]):
        cell = run.base.Local(True)
        for _ in range(copies):
            for h, y in enumerate([0, 1, 1, 0]):
                cell.teach(h, y)
        cells[i] = cell
    return run.save(SimpleNamespace(cells=cells, keys={k: run.base.Contest.priority(v) for k, v in cells.items()}))


class Disagreement(unittest.TestCase):
    def test_metadata_selection_and_immutability(self):
        source = sample()
        pair = run.strongest(source)
        self.assertEqual(pair, ((1, '0110'), (5, '0110')))
        policy = run.Frozen(pair, 'Switch')
        policy.report(None, (0, 1), False)
        self.assertEqual(policy.readers(), pair[::-1])
        self.assertEqual(policy.pair, pair)
        self.assertEqual(source, sample())

    def test_no_false_trigger_on_agreement(self):
        pair = run.strongest(sample())
        for mode in ('Switch', 'Confirm', 'Hold'):
            reader = run.Frozen(pair, mode)
            for _ in range(100):
                reader.report((0, 0), (0, 0), False)
            self.assertEqual(reader.readers(), pair)
            self.assertFalse(reader.pending)

    def test_confirmation_ignores_agreements(self):
        pair = run.strongest(sample())
        net = run.Frozen(pair, 'Confirm')
        net.report(None, (0, 1), False)
        self.assertTrue(net.pending)
        for _ in range(128):
            net.report(None, (1, 1), True)
        self.assertEqual(net.readers(), pair)
        net.report(None, (1, 0), False)
        self.assertEqual(net.readers(), pair[::-1])
        net.report(None, (0, 1), False)
        net.report(None, (0, 1), True)
        self.assertFalse(net.pending)
        self.assertEqual(net.readers(), pair[::-1])

    def test_voting_partners_and_balance(self):
        source = sample()
        for arm, other in [('Count', 3), ('Rank', 5)]:
            active = run.Updating(source, arm)
            self.assertEqual(active.second, other)
            previous = [w[3] for w in source]
            active.report((0, 1), (0, 1), False)
            self.assertEqual(active.info(), [1, 0, 0, 77])
            for i, cell in active.cells.items():
                self.assertEqual(cell.seen, previous[i]+int(i in (1, other)))
            active.report((0, 1), (0, 1), False)
            self.assertEqual(active.lead, 5)
            self.assertEqual(source, sample())

    def test_two_queries_and_deferred_repair(self):
        pair = run.strongest(sample())
        net = run.Frozen(pair, 'Switch')
        x = [0]*24
        x[6] = 1
        bits, choices = run.predict(net.readers(), x)
        self.assertEqual(choices, (0, 1))
        net.report(bits, choices, False)
        self.assertEqual(choices, (0, 1))
        self.assertEqual(run.predict(net.readers(), x)[1], (1, 0))

    def test_disjoint_checkpoints(self):
        dates = [42, 171, *range(300, 306)]
        labels = run.milestones(dates)
        self.assertEqual(len(set(labels.values())), 13)
        self.assertEqual(labels['gap2'], 299)


if __name__ == '__main__':
    unittest.main()
