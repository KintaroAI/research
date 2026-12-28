"""F132 synthetic checks of interleaving, opening identity, evidence and vetoes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import first_gradual as runner
import first_gradual_score as score
import verify_first_gradual as review


class FirstGradual(unittest.TestCase):
    def test_gradual_uses_the_same_inputs_in_order(self):
        flags = np.zeros(12288, bool)
        flags[:8192:4] = True
        ids = np.arange(16384)
        x = review.rearrange(dict(Fresh=ids, Control=ids+5, fresh_labels=flags, tests=ids[:2]))
        p = x['Fresh']
        np.testing.assert_array_equal(x['Control'], p+5)
        np.testing.assert_array_equal(np.sort(p), ids)
        mask = x['fresh_labels'][:8192]
        np.testing.assert_array_equal(mask.reshape(8, 1024).sum(1), np.arange(32, 481, 64))
        for flag in (False, True):
            np.testing.assert_array_equal(p[4068:12260][mask == flag], 4068+np.flatnonzero(flags[:8192] == flag))
        self.assertEqual(score.first(mask), 22)

    def test_twice_initialization_is_the_same_as_the_single_one(self):
        self.assertEqual(runner.STARTS, review.OPENINGS)
        with TemporaryDirectory() as x:
            new, out, stage = [Path(x)/p for p in ('new', 'out', 'stage')]
            stage.mkdir()
            out.mkdir()
            (out/'data.npz').touch()
            for seed in runner.SEEDS:
                review.start.origin(new, seed).mkdir(parents=True)
            runner.link_openings(stage, new, out)
            for seed in runner.SEEDS:
                self.assertTrue((stage/seed/'Fresh'/'Rolling').samefile(review.start.origin(new, seed)))
            self.assertTrue((stage/'data.npz').samefile(out/'data.npz'))

    def test_mixed_backup_and_no_second_alarm(self):
        raw = np.zeros((4300, 128, 2), np.float32)
        flags = np.zeros(12288, bool)
        flags[[21, 31]] = True
        raw[[4089, 4099], :, 0] = 8.
        for i, t in ((4099, None), (4100, 4100)):
            x = raw[:i, :, 0]
            events = score.flag(score.losses(x))
            self.assertEqual(review.twice.crossing(x), t)
            proof = score.evidence(events, flags, t)
            self.assertEqual(proof, review.explain(raw, flags, t))
        self.assertEqual(proof, dict(previous=4090, backup=4096, age=4, plays=2, saved=1))

    def test_gates_and_optional_rolling_comparator(self):
        state = dict(trigger=4100, cost=dict(targets=99),
                     online={g: dict(pair=1.) for g in ('mix', 'story', 'play', 'return')},
                     probes={n: dict(play=dict(pair=1.), story=dict(pair=1.)) for n in ('4068', '12260', '16384')})
        state['probes']['4068']['play']['pair'] = 1.12
        data = {k: deepcopy(state) for k in runner.ARMS}
        data['Permanent']['cost']['targets'] = 100
        data['Single']['probes']['16384']['play']['pair'] = 1.05
        data['Rolling']['online']['mix']['pair'] = .92

        def result(plain=None, control=None):
            base, candidate = score.gates(data, 4090, plain, control)
            self.assertEqual(candidate, review.twice.judge(data, 4068, 4090, plain, base['passed']))
            return candidate

        self.assertFalse(result()['rolling'])
        self.assertTrue(result(control=4900)['passed'])
        data['Rolling']['trigger'] = None
        self.assertTrue(result()['passed'])
        self.assertFalse(result(plain=300)['passed'])
        for t in (None, 4089, 4197):
            data['Twice']['trigger'] = t
            self.assertFalse(result()['timely'])


if __name__ == '__main__':
    unittest.main()
