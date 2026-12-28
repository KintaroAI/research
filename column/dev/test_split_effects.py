"""Focused controls for C46 scoring, prior exclusions and edit equivalence."""
from functools import partial
from unittest import TestCase

from count_parser import UNIFORM, alternatives, choose
from discover_groups import compile_links
from piece_parser import CODES, PIECES
from split_effects import decisions, differences, domain, effects, empty, exposure, update
from test_variable_count import VOCAB, primitives


class SplitEffects(TestCase):
    def test_mean_matches_original(self):
        for weights in (UNIFORM.copy(), {k: i*i+2 for i, k in enumerate(PIECES)}):
            before = weights.copy()
            for raw in ('AB'*7, 'AABAABAABBABAAB', 'B'*15):
                for draws in [(0, 0), (3, 19)]:
                    baseline = choose(alternatives(raw), weights, True, draws)
                    result = decisions(raw, weights, draws)
                    self.assertEqual(result['Mean']['path'], baseline[0])
                    for avg, peak in zip(result['Mean']['scores'], result['Best']['scores'], strict=True):
                        self.assertLessEqual(avg, peak)
            self.assertEqual(weights, before)

    def test_uniform_normalization(self):
        # Uniform spelling odds are 2^-n even when the number of paths differs.
        for n in [14, 15]:
            for choice in decisions('A'*n, UNIFORM, (1, 2)).values():
                self.assertEqual(choice['scores'], [2.0**-n]*3)
                self.assertEqual(len(choice['path']), 6)

    def test_peak_and_mean_can_disagree(self):
        weights = {k: 5 if word in VOCAB.values() else 1 for k, word in PIECES.items()}
        record = decisions('BABAABAABAAAAAB', weights, (13, 5))
        self.assertEqual(record['Mean']['path'], 'MIIHI')
        self.assertEqual(record['Best']['path'], 'FFEIHI')
        self.assertEqual(differences([record], PIECES), {('BAB AAB', 'BA BA AB'): 1})

    def test_all_paths_and_exposure(self):
        paths = domain(VOCAB)
        self.assertEqual(len(paths), 3456)
        self.assertEqual(len(set(paths.values())), 3456)
        a, b, c = list(paths)[:3]
        row = dict(expansions=VOCAB, trials=[(paths[a], 0), (paths[b], 0)],
                   probes={'paths': [paths[b], paths[b]]})
        self.assertEqual(exposure(row, dict(records=[{'raw': c}])),
                         {a: 'Train', b: 'Probe', c: 'C45'})

    def test_equivalence(self):
        links = primitives()
        f = partial(compile_links, links)
        symbols = dict(VOCAB, d='BB')
        links.update({k: f(v) for k, v in {**PIECES, **symbols}.items()})
        # Replacing the first two AB calls or two ABA/BAB calls differs in effect.
        cue = {'0': dict(width=2, target='A', winner='A')}
        self.assertEqual(effects('vvv', 'EEE', symbols, cue, f), 'SS')
        self.assertEqual(effects('vvv', CODES['ABA']+CODES['BAB'], symbols, cue, f), 'DM')
        # A double reflection cancels. Different spans can give identical maps.
        self.assertEqual(effects('vvd', CODES['ABA']+CODES['BBB'], symbols, cue, f), 'EM')

    def test_gains_losses(self):
        record = dict(original='vvv', Mean=dict(path='EEE', effects='SSEDM'),
                      Best=dict(path='JM', effects='DESSM'))
        stats = empty()
        update(stats, record, VOCAB)
        self.assertEqual((stats['gains'], stats['losses'], stats['changed']), (1, 1, 1))
        stats = empty()
        update(stats, record, VOCAB, [1, 2])
        self.assertEqual(stats['Best']['perfect'], 1)
        self.assertEqual(stats['Best']['exact'], 0)
        self.assertEqual(stats['Best']['requests'], 2)
        self.assertEqual(stats['gains'], 0)
