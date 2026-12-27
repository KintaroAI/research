import unittest
from itertools import accumulate, pairwise, product
from math import prod

from group_boundaries import compile_links, fit, transform
from learned_cuts import fit_pooled
from piece_parser import CODES, PIECES, SCALE, best_path, lattice, segment, update


def alternatives(text):
    for sizes in product((2, 3), repeat=6):
        if sum(sizes) == len(text):
            positions = accumulate(sizes, initial=0)
            yield ''.join(CODES[text[i:j]] for i,j in pairwise(positions))


class ParserTest(unittest.TestCase):
    def test_all_lengths_and_tie_order(self):
        for n in range(12, 19):
            raw = ('ABBABA' * 3)[:n]
            graph = lattice(raw)
            paths = list(alternatives(raw))
            for w in (dict.fromkeys(PIECES, SCALE), {k:(i % 4 + 1) for i,k in enumerate(PIECES)}):
                scores = [prod(w[k] for k in p) for p in paths]
                winners = [p for p,s in zip(paths, scores) if s == max(scores)]
                for rank, p in enumerate(winners):
                    self.assertEqual(best_path(graph, w, rank), (p, len(winners)))
                mass = sum(scores)
                updated = update(graph, w)
                for k in PIECES:
                    count = sum(p.count(k)*s for p,s in zip(paths, scores))
                    self.assertEqual(updated[k]-w[k], (SCALE*count + mass//2)//mass)

    def test_invalid_input(self):
        for raw in ('A'*11, 'A'*19, 'ABCDEFGHIJKLMNO'):
            with self.assertRaises(ValueError):
                lattice(raw)

    def test_first_choice_and_prefix(self):
        stream = ['AAABBBBABBBBAAA', 'AB'*8, 'AAAABBBABABBAAA'] * 10
        paths, log = segment(stream, 0, True, (3, 30))
        uniform, shadow = segment(stream, 0, False, (3, 30))
        self.assertEqual(paths[0], uniform[0])
        self.assertEqual(log['weights'], shadow['weights'])
        self.assertEqual(log['edges'], shadow['edges'])
        self.assertEqual(log['ties'][0], 20)
        early, partial = segment(stream[:3], 0, True, (3,))
        self.assertEqual(early, paths[:3])
        self.assertEqual(log['weights']['3'], partial['weights']['3'])

    def test_recurring_pieces_change_future_choice(self):
        # Six forced AA pieces raise its weight. AAB + BB is now less likely than AA + BBB.
        observations = ['A'*12, 'AABBB'+'BB'*4]
        paths, log = segment(observations, 0, True, (1,))
        self.assertEqual(log['weights']['1'][CODES['AA']], 7*SCALE)
        self.assertEqual(paths[1][0], CODES['AA'])
        self.assertEqual(log['ties'][1], 5)

    def test_scorer_matches_c40(self):
        labels = ''.join(map(chr, range(65,101)))
        primitives = {s:[labels.index(k) for k in transform(labels, s, ())] for s in 'AB'}
        maps = {k: compile_links(primitives, s) for k,s in PIECES.items()}
        paths = ['DDDDDD','DEFGHI','OOOOOO','JKLMNO']*16
        hits = [0,1,0,1]*16
        actual, cost = fit_pooled(primitives, paths, {'x':hits})
        self.assertEqual(cost, dict(windows=64*21, updates=64*48))
        self.assertEqual(actual['x'], fit(maps, paths, hits))
