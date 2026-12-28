"""C55 scheduling, control integrity and per-pattern measurement."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from random_exploration import (POLICIES, controls, frozen_forecast, least_practiced,
                                random_overrides, schedule)


class ExplorationTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_schedules(self):
        random = {p: [i for i in range(1, 65) if schedule(p, i) == 'Random'] for p in POLICIES}
        self.assertEqual(random['Random'], list(range(1, 65)))
        self.assertEqual(random['Shared'], [])
        self.assertEqual(random['Warmup'], list(range(1, 17)))
        self.assertEqual(random['Periodic'], list(range(4, 65, 4)))
        for t in (0, 65):
            with self.assertRaises(ValueError):
                schedule('Periodic', t)
        with self.assertRaises(ValueError):
            schedule('Spaced', 8)

    def test_override_counts_ties_only_if_choice_changes(self):
        def example(n, score):
            return dict(step=n, shared=True, chosen=[0, 0], scores=[[.25, 0], [0, score]])
        steps = [example(4, .25), example(8, .5), example(12, .125)]
        self.assertEqual(random_overrides('Periodic', steps), 1)
        self.assertEqual(random_overrides('Warmup', steps), 1)
        self.assertEqual(random_overrides('Shared', steps[:1]), 0)

    def test_ties_and_missing_classes(self):
        self.assertEqual(least_practiced([dict(count=i) for i in [0, 3, 2, 0]]), [0, 3])
        self.assertEqual(least_practiced([dict(count=i) for i in [12, 12, 20, 20]]), [0, 1])

    def test_frozen_count_readout(self):
        counts = torch.ones((8, 4))
        counts[2, 1] += 4
        cell = dict(prototypes=torch.eye(8).tolist(), counts=counts.tolist())
        p = frozen_forecast([cell]*4, torch.eye(8))
        self.assertEqual(p[2].tolist(), [.125, .625, .125, .125])
        self.assertEqual(p[0].tolist(), [.25]*4)

    def test_reject_changed_controls(self):
        with TemporaryDirectory() as d:
            (Path(d)/'evidence.json').write_text('[]')
            with self.assertRaises(ValueError):
                controls(Path(d))
