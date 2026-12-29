from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
import torch

import channel_names as task


class TestNames(TestCase):
    def test_controls(self):
        oracle, wrong, biased = task.story_name.controls([dict(original=1)]*10)
        self.assertEqual((1., 10), (oracle['accuracy'], oracle['both']))
        self.assertEqual((0., 0), (wrong['accuracy'], wrong['both']))
        self.assertEqual((.5, 0), (biased['accuracy'], biased['both']))

    def test_scoring(self):
        # A toy model knows only the previous byte. Score every byte up to the boundary.
        ids = np.zeros((2, 2, 2, 512), dtype='u1')
        rows = [dict(target=32, pair=['Tom', 'Sam']), dict(target=508, pair=['Lily', 'Lucy'])]
        for case, r in enumerate(rows):
            for i, first in enumerate(r['pair']):
                for j, later in enumerate(r['pair']):
                    ids[case, i, j, 1:1+len(first)] = list(first.encode())
                    ids[case, i, j, r['target']:r['target']+len(later)] = list(later.encode())

        def predict(x):
            return (torch.arange(256).float()[None, None, :]*.01+x[..., None]*.001).bfloat16()

        with patch.object(task.audit, 'WIDTH', 512), patch.object(task.story_name, 'T', 512):
            fn = task.wrapper(predict)
            a = task.audit.log_scores(fn, rows, ids, False, 'cpu')
            b = task.story_name.score(fn, rows, torch.tensor(ids), device='cpu')
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            self.assertEqual(a.shape, (2, 2, 2))
            self.assertTrue((a[1] < a[0]).all())

    def test_second_byte_leak(self):
        rows = [dict(target=12, pair=['Lily', 'Lucy'])]*2
        ids = np.zeros((2, 2, 2, 512), dtype='u1')

        def leak(x):
            moved = x.clone()
            moved[:, 12] = x[:, 13]
            return moved.float().unsqueeze(-1)

        self.assertEqual(255., task.suffix(leak, rows, ids, 'cpu'))
        self.assertEqual(0., task.suffix(lambda x: x.float().unsqueeze(-1), rows, ids, 'cpu'))

    def test_fourth_byte_leak_after_short_pilot_pair(self):
        rows = [dict(target=12, pair=['Tom', 'Sam'])]*2 + [dict(target=12, pair=['Lily', 'Lucy'])]*2
        ids = np.zeros((4, 2, 2, 512), dtype='u1')

        def leak(x):
            out = x.clone()
            out[:, 14] = x[:, 15]
            return out.float().unsqueeze(-1)

        self.assertEqual(0., task.suffix(leak, rows[:2], ids[:2], 'cpu'))
        self.assertEqual(255., task.suffix(leak, rows, ids, 'cpu'))

    def test_decision(self):
        cases = [dict(dense=90, cycle=89, ci=[-.08, .02]) for _ in range(2)]
        self.assertEqual('retained', task.decisions(cases))
        cases[0]['ci'] = [-.25, -.14]
        self.assertEqual('uncertain', task.decisions(cases))
        cases[1]['ci'] = [-.20, -.15]
        self.assertEqual('deficit', task.decisions(cases))
        cases[0]['dense'] = 57
        self.assertEqual('weak-control', task.decisions(cases))

    def test_paired_interval(self):
        n = task.COUNTS[-1]
        rows = [dict(original=1)]*n
        fits = {f'{arm}2048-{seed}': dict(raw=np.tile(np.eye(2), (n, 1, 1)))
                for arm in ('Dense', 'Cycle') for seed in task.SEEDS}
        draws = np.random.default_rng(168).integers(n, size=(5000, n))
        out = task.contrasts(fits, rows, 2048, draws)
        self.assertEqual(out['decision'], 'retained')
        self.assertEqual(out['pairs'][0]['ci'], [0., 0.])
        for key in fits:
            if key.startswith('Cycle'):
                fits[key]['raw'] = fits[key]['raw'][:, :, ::-1]
        out = task.contrasts(fits, rows, 2048, draws)
        self.assertEqual(out['decision'], 'deficit')
        self.assertEqual(out['pairs'][1]['ci'], [-1., -1.])


if __name__ == '__main__':
    main()
