"""F173 audit fixtures, including the exact F166 schedule on a uniform clock."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import channel_clock as train
import channel_stories
import check_channel_clock as check
from normalized_cost import signature


def fixture():
    # At exactly 128 updates/s the 20k time horizon must recover F166's rates.
    times = [500, 1000, *range(2000, 20000, 2000), 19800, 19980, 19998, 19999, 20000]
    blocks = [dict(step=n, seconds=n/128) for n in times]
    history = [dict(step=n, seconds=n/128, bpb=1.05, accuracy=.75)
               for n in channel_stories.EVAL]
    return dict(step=20000, blocks=blocks, budget=20000/128, history=history,
                status='complete', report=dict(bpb=1., accuracy=.75))


def comparisons():
    return {f'{arm}-{seed}': dict(**fixture(), arm=arm, seed=seed, seconds=20000/128)
            for seed in check.old.SEEDS for arm in ('Cycle', 'Dense', 'Butterfly')}


class ClockAudit(unittest.TestCase):
    def setUp(self):
        self.row = fixture()
        self.rates = channel_stories.rates().numpy()

    def audit(self):
        times = check.clock(self.row, self.rates)
        check.history(self.row, times, 3.3)

    def test_seeded_draws(self):
        old = signature(channel_stories.draws(1461))
        idx = check.draws(1461, old)
        self.assertEqual(idx.shape, (100000, 4))
        self.assertTrue((idx[:20000] == channel_stories.draws(1461)).all())
        with self.assertRaises(AssertionError):
            check.draws(1462, old)

    def test_full_schedule_and_tampering(self):
        self.audit()
        self.rates[15200] = self.rates[15201]
        with self.assertRaises(AssertionError):
            self.audit()
        self.rates = channel_stories.rates().numpy()
        self.row['blocks'][-4]['seconds'] += .1
        with self.assertRaises(AssertionError):
            self.audit()
        self.row = fixture()
        del self.row['blocks'][-2]
        with self.assertRaises(AssertionError):
            self.audit()

    def test_dynamic_schedule(self):
        self.assertEqual(tuple(train.JOBS), check.JOBS)
        for ms in (9.55, 15.53):
            budget = 743.
            k, sec = 0, 0.
            blocks, chunks = [], []
            while sec < budget:
                end = train.next_step(k, sec, budget)
                chunks.append(train.rates(k, end, sec, budget))
                # Vary the simulated step cost across synchronizations.
                sec += (end-k)*ms/1000*(1.005 if len(blocks) % 2 else .995)
                blocks.append(dict(step=end, seconds=sec))
                k = end
            row = dict(step=k, budget=budget, blocks=blocks)
            rates = torch.cat(chunks).numpy()
            self.assertEqual(check.clock(row, rates)[k], sec)
            self.assertTrue(check.matched(sec, budget))
            rates[36000] = self.rates[-1]
            with self.assertRaises(AssertionError):
                check.clock(row, rates)

    def test_archive_trace(self):
        before = np.ones((20000, 2), dtype=np.float32)
        after = before.copy()
        after[14000:] = 0.
        self.assertEqual(check.common_trace(before, after, self.rates),
                         dict(compared=14000, equal_rows=14000, first_change=None))
        after[111, 1] = .9
        self.rates[8000] = 0.
        self.assertEqual(check.common_trace(before, after, self.rates),
                         dict(compared=8000, equal_rows=7999, first_change=112))

    def test_record_binding(self):
        key = 'Cycle-1461'
        idx = torch.arange(400000).view(-1, 4)
        ref = dict(arm='Cycle', seed=1461, initial='weights', width=2048, parameters=13144064)
        info = dict(device='gpu', budgets={'1461': self.row['budget']}, bigram=3.3)
        self.row.update(**ref, device='gpu', setup='setup hash', draws=signature(idx),
                        used_draws=signature(idx[:20000]), rates=signature(torch.from_numpy(self.rates)))
        with tempfile.TemporaryDirectory() as d:
            np.save(Path(d)/(key+'-rates.npy'), self.rates, allow_pickle=False)
            args = (info, dict(setup='setup hash'), ref, idx)
            elapsed, _ = check.check_record(Path(d), key, self.row, *args)
            self.assertEqual(elapsed, self.row['budget'])
            for name in ('setup', 'device', 'initial', 'draws', 'used_draws', 'rates', 'budget'):
                with self.assertRaises(AssertionError, msg=name):
                    check.check_record(Path(d), key, self.row | {name: 'corrupt'}, *args)

    def test_shifted_clock_and_missing_validation(self):
        self.row['history'][7]['seconds'] += .01
        with self.assertRaises(AssertionError):
            self.audit()
        self.row = fixture()
        self.row['history'].pop(3)
        with self.assertRaises(AssertionError):
            self.audit()

    def test_cross_budget_and_match(self):
        self.row['blocks'][-1]['seconds'] += 1
        self.row['history'][-1]['seconds'] += 1
        with self.assertRaises(AssertionError):
            self.audit()
        self.row.update(status='unmatched', report=None)
        self.audit()
        self.row['blocks'].append(dict(step=20001, seconds=20000/128+2))
        self.row['step'] = 20001
        self.rates = np.append(self.rates, np.float32(.00003))
        with self.assertRaises(AssertionError):
            self.audit()

    def test_bigram_and_regression_stop(self):
        for reason in ('bigram', 'regression'):
            self.row = fixture()
            self.row['history'][5]['bpb'] = 4. if reason == 'bigram' else 2.
            if reason == 'regression':
                self.row['history'][4]['bpb'] = 2.
            with self.assertRaises(AssertionError):
                self.audit()
            self.row.update(step=6000, status=reason, report=None)
            self.row['history'] = self.row['history'][:6]
            self.row['blocks'] = self.row['blocks'][:5]
            self.rates = self.rates[:6000]
            self.audit()
            self.rates = channel_stories.rates().numpy()

    def test_nonfinite_last_block_is_charged(self):
        self.row.update(status='nonfinite', report=None)
        self.row['history'].pop()
        self.audit()
        fits = comparisons()
        fits['Cycle-1461'].update(self.row)
        result = check.summarize(fits, comparisons())
        self.assertEqual(result['training_seconds'], 4*20000/128)
        self.assertFalse(result['complete'])
        self.assertEqual(result['contrasts']['Cycle']['verdict'], 'inconclusive')

    def test_competition(self):
        fits = comparisons()
        fits['Cycle-1461']['report']['bpb'] = 1.05
        fits['Cycle-1462']['report']['bpb'] = .8
        for seed in check.old.SEEDS:
            fits[f'Butterfly-{seed}']['report']['bpb'] = 1.051
        ref = comparisons()
        result = check.summarize(deepcopy(fits), ref)
        self.assertTrue(result['complete'])
        self.assertEqual(result['contrasts']['Cycle']['verdict'], 'pass')
        self.assertFalse(result['contrasts']['Cycle']['lower_loss'])
        self.assertEqual(result['contrasts']['Butterfly']['verdict'], 'fail')
        fits['Cycle-1461']['report']['bpb'] = .99
        fits['Butterfly-1462']['report']['bpb'] = .95
        result = check.summarize(deepcopy(fits), ref)
        self.assertTrue(result['contrasts']['Cycle']['lower_loss'])
        self.assertEqual(result['contrasts']['Butterfly']['verdict'], 'inconclusive')
        fits['Cycle-1461']['seconds'] -= .001
        del fits['Butterfly-1461']
        result = check.summarize(fits, ref)
        self.assertFalse(result['complete'])
        self.assertEqual(result['missing'], ['Butterfly-1461'])
        self.assertFalse(result['contrasts']['Cycle']['lower_loss'])
        self.assertEqual(result['contrasts']['Cycle']['verdict'], 'inconclusive')
        self.assertEqual(result['contrasts']['Butterfly']['verdict'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()
