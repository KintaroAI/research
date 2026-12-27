"""Known cases, plus agreement with C42 when the count is supplied."""
from fractions import Fraction
from itertools import accumulate, pairwise, product
from math import comb, prod
import unittest

from count_parser import UNIFORM, alternatives, choose, marginal, segment
from group_boundaries import fit, transform
from learned_cuts import compile_links, fit_pooled
from piece_parser import CODES, PIECES, SCALE, best_path, update


class UnknownCount(unittest.TestCase):
    def test_uniform_count_then_split(self):
        for n in range(12, 19):
            graphs = alternatives('A'*n)
            counts = list(range((n+2)//3, n//2+1))
            self.assertEqual([len(g) for g in graphs], counts)
            masses, _ = marginal(graphs, UNIFORM)
            self.assertEqual(len(set(masses)), 1)
            for index, k in enumerate(counts):
                size = comb(k, n-2*k)
                decisions = set()
                for rank in range(size):
                    path, ways, ties, probs, _ = choose(graphs, UNIFORM, True, (index, rank))
                    self.assertEqual((len(path), ways, ties), (k, size, len(counts)))
                    self.assertEqual(probs, [1/len(counts)]*len(counts))
                    decisions.add(path)
                self.assertEqual(len(decisions), size)

    def test_spelling_evidence_by_hand(self):
        # ABABAB gives ABA+BAB or AB+AB+AB. Each count has one pattern.
        graphs = alternatives('ABABAB')
        weights = UNIFORM.copy()
        weights[CODES['AB']] *= 3
        # (1/8)^2 versus (3/6)^3. Posterior probabilities are 1/9 and 8/9.
        path, _, _, probs, updated = choose(graphs, weights, True, (0, 0))
        self.assertEqual(probs, [1/9, 8/9])
        self.assertEqual(path, CODES['AB']*3)
        self.assertEqual(updated[CODES['AB']], 3*SCALE + round(24*SCALE/9))
        self.assertEqual(updated[CODES['ABA']], SCALE + round(SCALE/9))
        blind, _, _, probs, shadow = choose(graphs, weights, False, (0, 0))
        self.assertEqual(probs, [0.5, 0.5])
        self.assertEqual(len(blind), 2)
        self.assertEqual(updated, shadow)

    def test_marginal_against_fractions(self):
        text = 'ABBABAAABABBAAA'
        weights = {key: i*SCALE for i, key in enumerate(PIECES, 1)}
        probabilities = {k: Fraction(w, sum(weights[t] for t in PIECES
                                             if len(PIECES[t]) == len(PIECES[k])))
                         for k, w in weights.items()}
        masses, uses = marginal(alternatives(text), weights)
        expected = []
        counts = dict.fromkeys(weights, Fraction())
        for size in (5, 6, 7):
            patterns = [x for x in product((2, 3), repeat=size) if sum(x) == len(text)]
            total = Fraction()
            for widths in patterns:
                offsets = accumulate(widths, initial=0)
                path = [CODES[text[a:b]] for a, b in pairwise(offsets)]
                score = prod(probabilities[k] for k in path)/len(patterns)
                total += score
                for k in path:
                    counts[k] += score
            expected.append(total)
        self.assertEqual([Fraction(m, sum(masses)) for m in masses], [m/sum(expected) for m in expected])
        for k in PIECES:
            self.assertEqual(Fraction(uses[k], sum(masses)), counts[k]/sum(expected))

    def test_c42_special_case(self):
        weights = {k: i*SCALE for i, k in enumerate(PIECES, 1)}
        for n in range(12, 19):
            graph = next(g for g in alternatives(('AABBAB'*3)[:n]) if len(g) == 6)
            guess, ties, _, _, new = choose([graph], weights, True, (19, 15))
            self.assertEqual((guess, ties), best_path(graph, weights, 15))
            self.assertEqual(new, update(graph, weights))

    def test_prefix_and_shadow(self):
        raw = ['AAAABBBBABAB', 'ABBBBBAAAABAA', 'BABA'*4]*9
        first, early = segment(raw[:4], 0, True, (4,))
        guesses, logs = segment(raw, 0, True, (4, 27))
        _, shadow = segment(raw, 0, False, (4, 27))
        self.assertEqual(first, guesses[:4])
        self.assertEqual(early['weights']['4'], logs['weights']['4'])
        self.assertEqual(logs['weights'], shadow['weights'])
        self.assertEqual(logs['edges'], shadow['edges'])
        self.assertEqual(shadow['posterior'][0], [1/3]*3)
        for invalid in ('', 'A', 'AAAX'):
            with self.assertRaises(ValueError):
                alternatives(invalid)

    def test_padding_never_scores(self):
        labels = ''.join(map(chr, range(65, 101)))
        primitives = {s: [labels.index(k) for k in transform(labels, s, ())] for s in 'AB'}
        links = {k: compile_links(primitives, word) for k, word in PIECES.items()}
        paths = ['HIJO', 'EEFFEEF', 'DDDIII', 'EEFFEEFFE']*16
        hits = [1, 0, 0, 1]*16
        budgets = [6, 7, 7, 9]*16
        result, cost = fit_pooled(primitives, paths, {'x': hits}, budgets)
        self.assertEqual(result['x'], fit(links, paths, hits))
        self.assertEqual(cost['windows'], 16*(10+28+21+45))
        self.assertEqual(cost['padded'], 16*(21+28+28+45))
        self.assertEqual(cost['updates'], 8*sum(budgets))
