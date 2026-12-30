"""Synthetic F348 checks. Run inherited F342 assignment and decision tests too."""
import unittest
import numpy as np

import audit348
import gap_probe as probe
import gap_panel as panel
import resume_probe as base
from test_subword_resume import Resume

eq = np.testing.assert_array_equal


class Gap(unittest.TestCase):
    def test_swap_record_only(self):
        arrival, trials = panel.assignment()
        tokens = np.broadcast_to(np.arange(224), (8704, 224)).copy()
        packet = dict(windows=tokens, arrival=arrival, trials=trials)
        a, b = [panel.panel(packet, k) for k in panel.CONDITIONS]
        for k in ('arrival', 'trials'):
            eq(a[k], b[k])
        eq(a['windows'][:, :64], tokens[:, 32:96])
        eq(b['windows'][:, :64], tokens[:, :64])
        eq(a['windows'][:, 64:], b['windows'][:, 64:])
        eq(a['windows'][:, 64:], tokens[:, 96:])
        tokens[:, 64:96] += 900
        eq(panel.panel(packet, 'Gap32')['windows'], b['windows'])
        self.assertFalse(np.array_equal(panel.panel(packet, 'Adjacent')['windows'], a['windows']))
        with self.assertRaises(AssertionError):
            panel.panel(packet, 'missing')

    def test_assignment(self):
        arrival, trials = panel.assignment()
        eq(np.sort(arrival.ravel()), np.arange(8704))
        eq(np.sort(trials[:512]), np.arange(512))
        eq(np.sort(trials[512:]), np.arange(512, 8704))
        for t in (trials[:512], trials[512:]-512):
            eq(np.bincount(t%4), np.full(4, len(t)//4))
            self.assertFalse(np.array_equal(t%4, np.arange(len(t))%4))
            swap, groups = base.exchange(t//4)
            eq(swap[swap], np.arange(len(t)))
            eq(np.sort(groups.ravel()), np.arange(len(t)))

    def test_train_overlap(self):
        texts = np.arange(5*224, dtype='<u2').reshape(5, 224)+1
        x = np.r_[texts[0, :64], texts[1, 32:96], texts[2, 96:192], texts[3, 96:]]
        rows = list(enumerate(texts))
        retained, matches = panel.archive(rows, x, np.ones(10000, dtype='i8'))
        self.assertEqual([j for j, _ in retained], [4])
        self.assertEqual(matches, dict(gap=1, adjacent=1, query=2, continuation=1))

    def test_cost_prefixes(self):
        price = np.ones((2, 4, 96))
        price[0, 1, 0] = 0
        price[0, 2, 1:32] = 0
        price[0, 3, 32:] = 0
        tie = np.array([[0, 1, 2, 3], [1, 3, 0, 2]])
        answer = probe.route(dict(price=price, tie=tie))
        eq(answer['One'], [1, 2])
        eq(answer['First32'], [2, 2])
        stats = probe.wins(price, np.array([3, 2]))
        self.assertEqual(stats['One']['wins'], 0)
        self.assertEqual(stats['First32']['ties'], 1)
        self.assertEqual(stats['Likelihood']['wins'], 1)

    def test_both_pilots_required(self):
        pilot = {k:dict(gain=.02, over_suffix=.01) for k in panel.CONDITIONS}
        self.assertTrue(probe.passed(pilot))
        for k in panel.CONDITIONS:
            self.assertFalse(probe.passed({**pilot, k:dict(gain=.019, over_suffix=.2)}))
            self.assertFalse(probe.passed({**pilot, k:dict(gain=.02, over_suffix=0.)}))

    def test_paired_signs(self):
        truth = np.arange(16)%4
        groups = np.arange(16).reshape(2, 8)
        damaged = (truth+1)%4
        a = {k:(truth, np.ones((16, 32))) for k in probe.COMPARE}
        b = {k:(damaged, np.full((16, 32), 2.)) for k in probe.COMPARE}
        values = {name:{k:dict(correct=(use == truth).astype(float), cost=loss.mean(1))
                        for k, (use, loss) in packet.items()}
                  for name, packet in zip(panel.CONDITIONS, (a, b), strict=True)}
        sym = probe.changes(values, groups)
        independent = audit348.paired(a, b, groups, truth)
        for k in probe.COMPARE:
            for tag in ('lost', 'extra'):
                self.assertEqual(sym[k][tag]['estimate'], 1)
                eq(sym[k][tag]['ci95'], [1., 1.])
                eq(sym[k][tag]['ci95'], independent[k][tag]['ci95'])


if __name__ == '__main__':
    unittest.main()
