"""C45. Matching, label isolation, exhaustive substitution and pair weighting."""
from collections import Counter
from itertools import product
import unittest

from count_parser import UNIFORM
from matched_moves import (ARMS, candidates, compare, coverage, expand, parse,
                           positions, rates, score_buttons, transition_counts)
from piece_parser import CODES, PIECES
from test_variable_count import VOCAB, primitives
from learned_cuts import compile_links


class MatchedMoves(unittest.TestCase):
    def test_population_and_exclusions(self):
        bins = candidates(VOCAB)
        self.assertEqual(sorted(k for k, g in bins.items() if len(g) == 2),
                         [(14, 4), (14, 5), (15, 6)])
        self.assertEqual([len(bins[14, 4][k]) for k in (5, 6)], [40, 240])
        excluded = list(bins[14, 5][5].values())
        self.assertEqual(len(excluded), 10)
        data = dict(expansions=VOCAB, trials=[[p, ''] for p in excluded[:9]],
                    probes={'paths': excluded[-2:]})
        support, eligible = coverage(data)
        self.assertEqual(support[1]['train'], [9, 0])
        self.assertEqual(support[1]['prior'], [1, 0])
        self.assertEqual(support[1]['left'], [0, 480])
        self.assertEqual(support[1]['pairs'], 0)
        self.assertFalse(any(len(k) == 14 and k.count('B') == 5 for k in eligible))
        self.assertEqual(list(eligible), sorted(eligible))

    def test_frozen_input(self):
        weights = UNIFORM.copy()
        raw = 'AB'*7
        for k in (5, 6, 7):
            self.assertEqual(len(parse(raw, 'Known', weights, (1, 2), k)['path']), k)
        for arm in ('Blind', 'Infer'):
            with self.assertRaises(AssertionError):
                parse(raw, arm, weights, (1, 2), 5)
            self.assertEqual(parse(raw, arm, weights, (2, 0))['posterior'], [1/3]*3)
        self.assertEqual(weights, UNIFORM)

    def test_adjacent_overlaps(self):
        self.assertEqual(transition_counts('AAAABBA'), (3, 1, 1, 1))
        self.assertEqual(transition_counts('AABAA'), transition_counts('AAABA'))
        self.assertNotEqual(transition_counts('AAAB'), transition_counts('AABA'))

    def test_substitution_positions(self):
        links = primitives()
        links.update({k: compile_links(links, v) for k, v in PIECES.items()})
        links['C'] = list(range(36, 72))
        cues = {'1': dict(width=3, target='A', winners=dict.fromkeys(ARMS, 'A')),
                '0': dict(width=2, target='B', winners=dict.fromkeys(ARMS, 'B'))}
        self.assertEqual([i for c, i in positions(cues, 5)], [0, 1, 2, 3, 0, 1, 2])
        row = dict(skills=links, buttons=list(range(36)), tiles=['02'+'0'*34],
                   expansions=VOCAB, cues=cues)
        exact = CODES['AB']*6
        short = (CODES['ABA'] + CODES['BAB'])*2
        self.assertEqual(expand(exact, PIECES), expand(short, PIECES))
        r = dict(original='v'*6, tile=0, arms={'Infer': {'path': exact},
                                              'Blind': {'path': short}})
        score_buttons(row, r)
        self.assertEqual(r['arms']['Infer']['answers'], r['truth'])
        self.assertEqual(r['arms']['Blind']['answers'].count(-1), 4)
        self.assertEqual(r['arms']['Blind']['shared'], r['arms']['Blind']['answers'])

    def test_balanced_not_pooled(self):
        cell = dict(sides=[dict(total=n, correct=k, exact=k, spans=n, answers=k, kept=k)
                           for n, k in [(2, 2), (10, 0)]], pairs=20, both=0, both_exact=0)
        self.assertEqual(rates(cell)['count'], 0.5)
        self.assertEqual(rates(cell)['both'], 0)

    def test_crosses_equal_direct_pairs(self):
        bins = candidates(VOCAB)
        groups = []
        for k in (5, 6):
            side = []
            for n, (text, original) in enumerate(bins[14, 4][k].items()):
                if n == 17:
                    break
                exact = ''.join(CODES[VOCAB[t]] for t in original)
                guess = exact if n % 3 else parse(text, 'Blind', UNIFORM, (2, n))['path']
                side.append(dict(original=original, raw=text, truth=[],
                                 arms={'Infer': dict(path=guess, answers=[])}))
            groups.append(side)
        c = compare(dict(cues={}, expansions=VOCAB), groups, 'Infer')
        counts = Counter()
        for a, b in product(*groups):
            ok = all(len(r['original']) == len(r['arms']['Infer']['path']) for r in (a, b))
            same = transition_counts(a['raw']) == transition_counts(b['raw'])
            counts.update(pairs=1, both=ok, adjacent=same, adjacent_both=ok and same)
        for k, value in counts.items():
            self.assertEqual(c[k], value)
