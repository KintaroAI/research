import unittest

import numpy as np
import torch

import new_passages as p


class TestPassages(unittest.TestCase):
    def test_last_block_and_coverage(self):
        for n in (9, 11, 128, 129, 130, 249, 250, 251, 12288, 24576, 32768, 65536):
            covered = []
            for start, length in p.blocks(n):
                self.assertTrue(8 <= length <= 128)
                self.assertLess(start+length, n)
                covered.extend(range(start+8, start+length+1))
            self.assertEqual(covered, list(range(8, n)))

    def test_scores_and_lookahead(self):
        torch.set_num_threads(2)
        model = p.te.Model(200, 0).eval()
        for n in (9, 129, 130, 251, 8+121*16+1):
            raw = (p.sn.ALPHABET*100)[:n]
            d = p.transformer(model, raw)
            p.prefix_check(model, raw, d)
            self.assertEqual(len(d['Joint27']), n-8)
            np.testing.assert_array_equal(d['history'], 8+np.arange(n-8)%121)
            self.assertTrue((d['Joint27'] < d['Joint256']).all())
        altered = raw[:119]+b'a'*(len(raw)-119)
        other = p.transformer(model, altered)
        # Changing targets and later positions cannot affect earlier losses.
        np.testing.assert_array_equal(other['Joint27'][:111], d['Joint27'][:111])

    def test_known_two_alphabets(self):
        class Uniform:
            def __call__(self, idx):
                return (torch.zeros((*idx.shape, 256)),)
        d = p.transformer(Uniform(), b'something is here')
        np.testing.assert_allclose(d['Joint256'], 8.)
        np.testing.assert_allclose(d['Joint27'], np.log2(27))

    def test_ordered_mirrors(self):
        for n in (12288, 32768):
            data = {k: np.random.default_rng(i).bytes(n) for i, k in enumerate('SG')}
            conditions = {k: (v, l) for k, v, l in p.streams(data)}
            self.assertEqual(len(conditions), 6)
            for scale in (64, 512):
                for first, side in enumerate('SG'):
                    raw, labels = conditions[f'{scale}-{side}']
                    self.assertEqual(labels[0], first)
                    if first:
                        np.testing.assert_array_equal(labels, 1-conditions[f'{scale}-S'][1])
                    for idx, k in enumerate('SG'):
                        self.assertEqual(np.frombuffer(raw, np.uint8)[labels == idx].tobytes(), data[k])

    def test_decision_and_stop(self):
        def case(delta):
            return {'all': {'8D': 2., 'Pair': 2+delta, 'Hybrid': 2.05+delta},
                    'gain': delta, 'vs_original': 1.}
        cases = {f'{n}-{k}': case(.02 if n == 512 else -.02)
                 for n in (512, 64) for k in 'SG'}
        self.assertTrue(p.decision(cases)['primary'])
        cases['512-G'] = case(-.1)
        self.assertFalse(p.decision(cases)['primary'])
        self.assertFalse(p.decision(cases)['stop'])
        cases['512-S'] = case(-.1)
        self.assertTrue(p.decision(cases)['stop'])


if __name__ == '__main__':
    unittest.main()
