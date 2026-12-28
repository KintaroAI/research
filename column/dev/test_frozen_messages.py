"""Unit tests for C74. Fixtures only, no experimental layouts."""
from itertools import product
import unittest

import frozen_messages as run

ORDER = list(range(24))
SLOTS = list(reversed(ORDER))
ZERO = [0]*24


def model(slots, stride):
    return tuple((run.base.INDEX[tuple(sorted((slots[j], slots[(j+stride) % 8])))], '0110') for j in range(8))


class Messages(unittest.TestCase):
    def test_disjoint_truth_and_unique_short_route(self):
        run.check_routes()
        for raw in product(range(2), repeat=8):
            z = run.send(model(ORDER, 1), raw)
            self.assertEqual(sum(z) % 2, 0)
            y = run.send(model(SLOTS, 2), run.pack(SLOTS, z, [0]*16))
            self.assertEqual(y, [sum((raw+raw)[i:i+4]) % 2 for i in range(8)])

    def test_freeze_is_detached(self):
        leaders = [[0, '0110', False, 0] for _ in range(8)]
        result = run.freeze({'end': {'leaders': leaders}})
        leaders[0][1] = '0000'
        self.assertEqual(run.send(result, [1]+ZERO[1:]), [1]*8)

    def test_wrong_forecast_passes_through_without_label(self):
        x = [1]+ZERO[1:]
        data = [(x, ZERO, [0]*16)]
        bad = ((0, '....'),)*8
        samples = run.datasets(data, ORDER, SLOTS, bad)
        self.assertEqual(samples['Learned'][0][0], ZERO)
        self.assertEqual(samples['Oracle'][0][0][-1], 1)
        for name in run.ARMS:
            self.assertEqual(samples[name][0][1][0], 1)
        good = run.datasets(data, ORDER, SLOTS, model(ORDER, 1))
        self.assertEqual(good['Learned'], good['Oracle'])
        self.assertNotEqual(good['Resampled'], good['Learned'])
        self.assertEqual(good['Resampled'], samples['Resampled'])

    def test_swap_depends_on_messages_and_both_answers(self):
        vectors = [(ZERO, ZERO, [0]*16), ([1]+ZERO[1:], ZERO, [1]*16)]
        a, b = run.datasets(vectors, ORDER, SLOTS, model(ORDER, 1))['Learned']
        out, stats = run.intervention(model(SLOTS, 2), [a], [b], SLOTS)
        self.assertEqual(out['normal'], out['noise'])
        self.assertEqual(out['swap'][0], run.base.bits(b[1]))
        self.assertEqual(sum(r['joint'] for r in stats), 4)
        self.assertEqual(sum(r['same_flips'] for r in stats), 0)
        constant = ((0, '1111'),)*8
        _, wrong = run.intervention(constant, [a], [b], SLOTS)
        self.assertEqual(wrong[0]['donor'], 1)
        self.assertEqual(wrong[0]['joint'], 0)
        _, filler = run.intervention(((0, '0011'),)*8, [a], [b], SLOTS)
        self.assertEqual(filler[0]['noise_flips'], 1)
        self.assertEqual(filler[0]['flips'], 0)

    def test_gates_require_conflicts_controls_and_competent_paths(self):
        scores = {k: dict(late=dict(errors=n), final=dict(errors=n),
                          swaps=dict(conflicts=1800, joint=1440 if n == 0 else 0, noise_flips=0))
                  for k, n in zip(run.ARMS, [0, 0, 2048, 2048], strict=True)}
        scores['Bottom'] = dict(receivers=[dict(exact=[True])]*8)
        scores['Learned']['paths'] = [True]*6+[False]*2
        contrasts = {a+'-'+b: {p: dict(n=4096, saved=2048, lost=0) for p in ('late', 'strict', 'final')}
                     for a, b in product(run.ARMS[:2], run.ARMS[2:])}
        self.assertTrue(run.gates(scores, contrasts)['passed'])
        contrasts['Learned-Raw']['strict']['n'] = 2047
        self.assertFalse(run.gates(scores, contrasts)['passed'])
        scores['Resampled']['late']['errors'] = 1800
        self.assertFalse(run.gates(scores, contrasts)['valid'])
        scores['Resampled']['late']['errors'] = 2048
        for a in run.ARMS:
            scores[a]['swaps']['conflicts'] = 1799
        self.assertFalse(run.gates(scores, contrasts)['valid'])


if __name__ == '__main__':
    unittest.main()
