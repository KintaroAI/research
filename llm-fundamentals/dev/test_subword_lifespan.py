"""CPU checks for F442, including an actual writer state exchange."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import audit442 as review
import subword_lifespan as study
import lifespan_data as data
import lifespan_score as score
import lifespan_train as train

eq = np.testing.assert_array_equal


class TestLifespan(unittest.TestCase):
    def test_assignments(self):
        for arm in score.ARMS:
            for g in (3, 4, 5):
                plan = score.slots(arm, g)
                eq(plan, review.assignments(arm, g))
                self.assertEqual(plan.shape, (60, 2))
                if arm == 'Rotate':
                    self.assertTrue((plan[:, 0] != plan[:, 1]).all())
                    self.assertEqual(len(set(map(tuple, plan))), g*(g-1))

    def test_exposure(self):
        x = np.array([0, 200, 400, 600, 800, 1000])
        earlier = np.array([128, 327, 450, 593, 792])
        eq(data.overlap(x, 128, earlier, 8), [False, True, True, True, False, False])
        words = [b'a', b'\n', b'b\n\n', b'\nb']
        ids = np.array([0, 1, 1, 0, 2, 3, 0, 1, 0, 0])
        eq(data.delimiters(ids, words), [False, True, True, False, True, True, False, False, False, False])

    def test_swaps(self):
        torch.manual_seed(4420)
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for i in range(2):
                paths[i] = Path(directory)/f'{i}.pt'
                tree = train.Tree('Mean')
                torch.save(tree.state_dict(), paths[i])
            with torch.no_grad():
                w = train.Active(paths, [0, 1], 'cpu')
                first = w.expected.copy()
                x = torch.randint(10000, (16, 64))
                same_rows = torch.cat([x, x])
                a = w.fixed.tree(same_rows)[-1]
                self.assertFalse(torch.equal(*a.chunk(2)))
                self.assertEqual(first[::-1], w.swap([1, 0]))
                b = w.fixed.tree(same_rows)[-1]
                self.assertTrue(torch.equal(a, b.roll(16, dims=0)))
                self.assertEqual(w.swap([0, 0]), [first[0]]*2)
                w.check()
                self.assertTrue(torch.equal(*w.fixed.tree(same_rows)[-1].chunk(2)))
                entry = train.snapshot(paths[0], Path(directory)/'trial.pt', False)
                self.assertEqual(first[0], entry['state'])
                self.assertEqual(entry['tensor'], sum(p.numel()*p.element_size() for p in tree.parameters()))

    def test_synthetic_paths(self):
        n = 100
        order = np.tile(np.arange(4), (n, 1))
        text = np.zeros((n, 64), dtype='u2')
        exact = np.zeros((n, 4, 4))
        exact[:, np.arange(3), np.arange(1, 4)] = 1
        def fixture(g):
            return dict(Short=exact, Long=exact, decoded=np.zeros((g+1, n, 64), dtype='u2'))
        archive = {'Start': fixture(2)}
        training = {}
        for arm in score.ARMS:
            for stage in (3, 4, 5):
                key = arm+'G'+str(stage)
                archive[key] = fixture(stage)
                training[key] = dict(steps=6000)
        result = score.score(archive, text, order, training)
        self.assertEqual(result['decision'], 'success')
        for g in (3, 4, 5):
            archive[f'BookendsG{g}']['decoded'][3, :10, 3] = 1
        r = score.score(archive, text, order, training)
        self.assertEqual(r['decision'], 'success')
        self.assertEqual(r['stages']['BookendsG4']['metrics']['G3']['lost'], 0)
        archive['BookendsG5']['decoded'][1, :3, 0] = 1
        r = score.score(archive, text, order, training)
        self.assertEqual(r['decision'], 'negative')
        self.assertEqual(r['intervals']['vsRotate-G1']['mean'], -.03)
        archive['BookendsG4']['decoded'][3, 10:25, 0] = 1
        r = score.score(archive, text, order, training)
        self.assertEqual(r['paths']['Bookends']['first_failure'], 4)
        training['RotateG4']['steps'] = 4096
        del training['RotateG5'], archive['RotateG5']
        r = score.score(archive, text, order, training)
        self.assertEqual(r['decision'], 'unresolved')
        self.assertEqual(r['paths']['Rotate']['status'], 'negative')

    def test_boundaries(self):
        study.reference_check()
        for y in ([False, .85, .45, .40], [True, .849, .45, .4],
                  [True, .85, .449, .40], [True, .85, .45, .399]):
            self.assertEqual(score.status(*y, []), 'negative')
        self.assertEqual(score.primary('inconclusive', True, []), 'inconclusive')


if __name__ == '__main__':
    unittest.main()
