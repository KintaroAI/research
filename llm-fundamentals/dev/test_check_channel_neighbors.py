"""Synthetic CPU timing fixtures for F172."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import check_channel_neighbors as check


def fixture():
    order = [f'{a}-{s}' for s in (1461, 1462)
             for a in ('Dense512', 'Dense768', 'Dense1024', 'Cycle256x2048')]
    rounds = []
    for i in range(8):
        labels = order[i:]+order[:i]
        times = {}
        for name in labels:
            p = (1+i)/10
            d = 1.1 if name.startswith('Dense768') and i != 7 else 1.
            times[name] = dict(prefill=[p, 2., p, p, 2.], decode=[d]*5)
        rounds.append(dict(order=labels, times=times))
    return dict(order=order, rounds=rounds, replays=32)


class Neighbors(unittest.TestCase):
    def test_counts_and_ties(self):
        result = check.analyze(fixture())
        self.assertEqual((result['rounds'], result['groups'], result['replays']), (8, 640, 20480))
        self.assertEqual(result['times']['Cycle256x2048-1461']['prefill'], .7)
        self.assertEqual(result['summary'], dict(decision='faster', pairs=[
            dict(seed=s, prefill=1., decode=1.1, wins=7, losses=0) for s in (1461, 1462)]))

    def test_paired_ratios_and_both_starts(self):
        trial = fixture()
        for i, row in enumerate(trial['rounds']):
            row['times']['Dense768-1461']['prefill'] = [i+1]*5
            row['times']['Cycle256x2048-1461']['prefill'] = [8-i]*5
        result = check.analyze(trial)
        self.assertEqual(result['summary']['pairs'][0]['prefill'], (.8+1.25)/2)
        trial['rounds'][0]['times']['Dense768-1462']['decode'] = [1.]*5
        self.assertEqual(check.analyze(trial)['summary']['decision'], 'unresolved')
        for seed in (1461, 1462):
            for row in trial['rounds']:
                row['times'][f'Dense768-{seed}']['decode'] = [1.]*5
                row['times'][f'Cycle256x2048-{seed}']['decode'] = [1.1]*5
            expected = 'unresolved' if seed == 1461 else 'slower'
            self.assertEqual(check.analyze(trial)['summary']['decision'], expected)
        for row in trial['rounds']:
            row['times']['Cycle256x2048-1461']['decode'] = [1.099]*5
        self.assertEqual(check.analyze(trial)['summary']['decision'], 'unresolved')

    def test_partial_and_invalid(self):
        for damage in (lambda r: r['rounds'].pop(), lambda r: r.update(replays=1),
                       lambda r: r['rounds'][2]['order'].reverse(),
                       lambda r: r['rounds'][2]['times'].pop('Dense512-1461'),
                       lambda r: r['rounds'][0]['times']['Dense768-1462']['decode'].pop()):
            trial = fixture()
            damage(trial)
            with self.assertRaises(AssertionError):
                check.analyze(trial)
        for bad in (0, float('nan'), True, float('inf'), -1):
            trial = fixture()
            trial['rounds'][0]['times']['Dense1024-1461']['prefill'][1] = bad
            with self.assertRaises(AssertionError):
                check.analyze(trial)

    def test_disk_and_tampering(self):
        timing = fixture()
        device = dict(name='test')
        trials = {name: dict(kv_bytes=8192*width, changed=.2, ablation=.1,
                             max_probability=.05, variation=.05, graph=1e-5)
                  for name, width in zip(timing['order'], [512, 768, 1024, 2048]*2, strict=True)}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            setup, log = out/'setup.json', out/'timing.json'
            setup.write_text(json.dumps(dict(device=device, trials=trials)))
            timing.update(setup=sha256(setup.read_bytes()).hexdigest(), seconds=30,
                          checks=trials, device=device, summary=check.analyze(timing)['summary'])
            log.write_text(json.dumps(timing))
            verified = check.verify(out)
            self.assertEqual(verified['timing'], sha256(log.read_bytes()).hexdigest())
            for damage in (lambda r: r.update(seconds=121), lambda r: r.update(seconds=1),
                           lambda r: r.update(device={}), lambda r: r.update(setup='stale'),
                           lambda r: r['checks']['Dense768-1462'].update(kv_bytes=1),
                           lambda r: r['checks']['Dense512-1461'].update(graph=.001),
                           lambda r: r['summary'].update(decision='slower'),
                           lambda r: r['rounds'][0]['times']['Dense768-1461'].update(decode=[.5]*5)):
                bad = deepcopy(timing)
                damage(bad)
                log.write_text(json.dumps(bad))
                with self.assertRaises(AssertionError):
                    check.verify(out)
            self.assertEqual(verified, json.loads((out/'verified.json').read_text()))


if __name__ == '__main__':
    unittest.main()
