"""Known cases for C54. Synthetic inputs only."""
from unittest import TestCase
import torch
from cell_curiosity import (BATCH, CELLS, POLICIES, Group, choose, compare,
                            evaluate, joint, metrics, train_step)


class CellCuriosityTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_shared_choice_and_ties(self):
        scores = torch.tensor([[.25, 0, .2], [0, .25, .2]], dtype=torch.float64)
        self.assertEqual(choose(scores, 'Shared', 1), ([0, 1], [2, 2], True))
        self.assertEqual(choose(scores, 'Independent', 1), ([0, 1], [0, 1], False))
        self.assertEqual(choose(scores, 'Random', 1), ([0, 1], [0, 0], True))
        self.assertEqual(choose(scores*0, 'Shared', 1), ([0, 0], [0, 0], True))

    def test_timing(self):
        scores = torch.eye(2)
        steps = {p: [t for t in range(1, 65) if not choose(scores, p, t)[2]]
                 for p in POLICIES}
        self.assertEqual(steps['Late'], list(range(57, 65)))
        self.assertEqual(steps['Spaced'], list(range(8, 65, 8)))
        self.assertEqual(steps['Shared'], [])
        self.assertEqual(len(steps['Independent']), 64)

    def test_competition_and_recruitment(self):
        g = Group()
        for cell in g.cells:
            cell.prototypes = torch.eye(8)
            cell.usage[4] = 0
        x = torch.full((1, 8), 1.)
        view = g.preview(x)
        self.assertTrue((view.responses.argmax(dim=2) == 0).all())
        self.assertEqual(g.observe(x[0], view.responses[:, 0], 2), [4]*CELLS)
        for i, cell in enumerate(g.cells):
            self.assertEqual(g.counts[i, 4, 2].item(), 2)
            self.assertEqual(g.counts[i, 0, 2].item(), 1)
            self.assertFalse(torch.equal(cell.prototypes[4], torch.eye(8)[4]))
            self.assertTrue(torch.equal(cell.prototypes[0], torch.eye(8)[0]))

    def test_local_forecast_variance(self):
        g = Group()
        for c in g.cells:
            c.prototypes = torch.eye(8)
        g.counts[:2, 0, 1] += 4
        v = g.preview(torch.eye(8))
        self.assertEqual(v.prediction[0].tolist(), [.1875, .4375, .1875, .1875])
        self.assertAlmostEqual(v.scores[0].item(), .046875)
        self.assertEqual(v.scores[1:].sum().item(), 0)

    def test_private_feedback_only_after_choice(self):
        groups = [Group(), Group()]
        x = torch.randn(BATCH, 16)
        seen = []
        def answer(side, index):
            self.assertTrue(all(torch.all(g.counts == 1) for g in groups))
            seen.append((side, index))
            return side
        row = train_step(groups, x, answer, 'Shared', 1)
        self.assertEqual(seen, [(0, 0), (1, 0)])
        self.assertEqual(row['predictions'], [[.25]*4]*2)
        for j, g in enumerate(groups):
            self.assertEqual((g.counts-1).sum(dim=(0, 1)).tolist(),
                             [CELLS if k == j else 0 for k in range(4)])

    def test_metrics_and_frozen_state(self):
        a = torch.tensor([[0., 1., 0., 0.]], dtype=torch.float64)
        p = joint(a, a.roll(2, 1))
        self.assertEqual(metrics(p, torch.tensor([7])), (0, 1))
        self.assertEqual(metrics(p, torch.tensor([1])), (2, 0))
        groups = [Group(), Group()]
        before = [g.state() for g in groups]
        row = evaluate(groups, torch.randn(5, 16), torch.ones(5, 2, dtype=torch.long), [])
        self.assertEqual(row['brier'], 15/16)
        self.assertEqual([g.state() for g in groups], before)

    def test_consistency_requires_all_checkpoints(self):
        def report(x, y):
            return {'runs': {'a': {'32': {'brier': x}, '64': {'brier': y}},
                             'b': {'32': {'brier': .5}, '64': {'brier': .5}}}}
        low = report(.4, .3)
        self.assertEqual(compare([low, low], 'a', 'b', (32, 64))[0], 'lower')
        for first in (.5, .6):
            self.assertEqual(compare([low, report(first, .3)], 'a', 'b', (32, 64))[0], 'mixed')
