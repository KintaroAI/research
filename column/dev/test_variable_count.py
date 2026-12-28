"""C44 controls for count balance, conditional learning and frozen tests."""
from collections import Counter
import unittest

from count_parser import UNIFORM, alternatives, segment
from frozen_tiles import transform
from learned_cuts import PIECES, compile_links, fit_pooled
from piece_parser import CODES, SCALE
from variable_count import (CASES, balanced_paths, case, expand, frozen_parse, starts,
                            substitute, supplied)

VOCAB = dict(u='AAA', v='AB', w='BA', q='AAB')


def primitives():
    letters = ''.join(map(chr, range(65, 101)))
    return {s: [letters.index(k) for k in transform(letters, s, ())] for s in 'AB'}


class VariableCount(unittest.TestCase):
    def test_balanced_stream(self):
        for copies in (1, 32, 213):
            paths = balanced_paths(VOCAB, 923, copies)
            self.assertEqual(Counter(case(p, VOCAB) for p in paths),
                             {f'{n}/{k}': copies for n, k in CASES})
            for path in paths:
                self.assertTrue(set(path) <= set(VOCAB))
        for n in (14, 15):
            self.assertEqual([len(g) for g in alternatives('A'*n)], [5, 6, 7])

    def test_known_conditioned_updates(self):
        # The same text has two different forced splits when the count is known.
        guesses, log = supplied(['ABABAB']*2, [2, 3], 1, (1, 2))
        self.assertEqual(guesses, [CODES['ABA']+CODES['BAB'], CODES['AB']*3])
        self.assertEqual(log['weights']['1'][CODES['AB']], SCALE)
        self.assertEqual(log['weights']['2'][CODES['AB']], 4*SCALE)
        self.assertEqual(log['weights']['2'][CODES['ABA']], 2*SCALE)
        self.assertEqual(log['posterior'], [[1, 0], [0, 1]])

    def test_forced_and_free(self):
        raw = ['AB'*7, 'AAA'*5, 'AB'*7, 'AAA'*5]
        choices, log = supplied(raw, [7, 5, 6, 6], 0, (4,))
        self.assertEqual(choices[:2], [CODES['AB']*7, CODES['AAA']*5])
        self.assertEqual([len(p) for p in choices], [7, 5, 6, 6])
        other, control = segment(raw, 0, True, (4,))
        self.assertEqual(log['edges'], control['edges'])
        self.assertEqual([expand(p, PIECES) for p in other], raw)

    def test_no_probe_updates(self):
        raw = ['AAB'*5, 'AAAB'*3+'BA']*4
        weights = UNIFORM.copy()
        first = frozen_parse(raw, 0, weights, 'Infer')
        self.assertEqual(first, frozen_parse(raw, 0, weights, 'Blind'))
        self.assertEqual(weights, UNIFORM)
        self.assertEqual(first[:2], frozen_parse(raw[:2], 0, weights, 'Infer'))
        with self.assertRaises(AssertionError):
            frozen_parse(raw, 0, weights, 'Infer', [6]*len(raw))

    def test_substitution_at_edges(self):
        links = primitives()
        links.update({k: compile_links(links, word) for k, word in PIECES.items()})
        links['C'] = list(range(36, 72))
        tile = '020'+'0'*33
        path = 'DEFII'
        for pos in (0, 2, 3):
            target = expand(path[:pos]+'HF'+path[pos+2:], PIECES)
            expected = transform(tile, target+'C', list(range(36))).index('1')
            self.assertEqual(substitute(links, tile, path, pos, 2, 'HF'), expected)
        self.assertEqual(substitute(links, tile, path, 4, 2, 'HF'), -1)
        self.assertEqual(substitute(links, tile, path, 5, 3, 'HF'), -1)

    def test_starts_and_custom_checkpoint(self):
        paths = ['D'*5, 'E'*6, 'F'*7]*10
        for width in (2, 3):
            chosen = starts(paths, width, 0)
            self.assertTrue(all(0 <= i <= len(p)-width for i, p in zip(chosen, paths, strict=True)))
        results, cost = fit_pooled(primitives(), paths, {'x': [0, 1, 0]*10}, [7]*30, (5, 30))
        self.assertEqual(list(results['x']), ['5', '30'])
        self.assertEqual(cost['windows'], 10*(15+21+28))
        self.assertEqual(cost['padded'], 28*30)
