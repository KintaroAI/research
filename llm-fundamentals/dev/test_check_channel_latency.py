"""F171. Synthetic event means and on-disk records only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import check_channel_latency as check


def fixture():
    labels = ['Dense2048', 'Cycle2048', 'Fixed2048', 'Butterfly2048',
              'Dense512', 'Cycle256x2048', 'Layer256x2048']
    rows = []
    for r in range(7):
        rotated = labels[r:]+labels[:r]
        decode = {'Dense2048': [100, 99, 98, 10, 9, 8, 7][r],
                  'Cycle2048': [90, 80, 70, 1, 1, 1, 7][r], 'Dense512': 8}
        times = {}
        for name in rotated:
            # Pooled prefill median is 0.6. The median of round medians is 0.4.
            p = (r+1)/10
            times[name] = dict(prefill=[p, .8, p, .8, p],
                               decode=[decode.get(name, 20)/1000]*5)
        rows.append(dict(order=rotated, times=times))
    return dict(order=labels, replays=32, rounds=rows)


class LatencyReview(unittest.TestCase):
    def test_medians_pairing_and_units(self):
        result = check.summarize(fixture())
        self.assertEqual(result['decision'], 'faster')
        self.assertEqual((result['rounds'], result['groups'], result['replays']), (7, 490, 15680))
        models = result['models']
        self.assertEqual(models['Dense512']['kv_bytes'], 4*1024**2)
        self.assertEqual(models['Layer256x2048']['kv_bytes'], 16*1024**2)
        cycle = models['Cycle2048']
        self.assertEqual(cycle['prefill']['ms'], .6)
        self.assertEqual(cycle['prefill']['by_round_ms'], [.1, .2, .3, .4, .5, .6, .7])
        self.assertEqual(cycle['decode']['ms'], .007)
        ratio = cycle['decode']['ratios']['Dense2048']
        self.assertAlmostEqual(ratio['median'], 1.4)
        self.assertEqual((ratio['faster'], ratio['slower']), (6, 0))
        self.assertEqual(cycle['decode']['ratios']['Dense512']['by_round'][-1], .008/.007)
        control = models['Dense512']['decode']['ratios']['Dense512']
        self.assertEqual(control, dict(median=1., by_round=[1.]*7, faster=0, slower=0))

    def test_primary_boundaries(self):
        for dense, cycle, wins, decision in [
                (1.1, 1., 6, 'faster'), (1., 1.1, 6, 'slower'),
                (1.2, 1., 5, 'unresolved'), (1., 1.2, 5, 'unresolved'),
                (1.099, 1., 7, 'unresolved'), (1., 1.099, 7, 'unresolved')]:
            record = fixture()
            for r, row in enumerate(record['rounds']):
                row['times']['Dense2048']['decode'] = [dense]*5
                row['times']['Cycle2048']['decode'] = [cycle if r < wins else dense]*5
            with self.subTest(dense=dense, cycle=cycle, wins=wins):
                self.assertEqual(check.summarize(record)['decision'], decision)

    def test_partial_and_malformed_records(self):
        record = fixture()
        def last(data):
            return data['rounds'][-1]['times']['Dense512']['decode']
        for change in [lambda t: t['rounds'].pop(), lambda t: t['rounds'].reverse(),
                       lambda t: t['rounds'][3]['order'].reverse(),
                       lambda t: t['rounds'][2]['times'].pop('Cycle256x2048'),
                       lambda t: t['rounds'][0]['times']['Fixed2048'].pop('decode'),
                       lambda t: t.update(replays=31), lambda t: last(t).pop()]:
            damaged = deepcopy(record)
            change(damaged)
            with self.assertRaises(AssertionError):
                check.summarize(damaged)
        for value in (0., -1., True, float('inf'), float('nan')):
            changed = deepcopy(record)
            last(changed)[-1] = value
            with self.assertRaises(AssertionError):
                check.summarize(changed)

    def test_saved_records_and_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            setup, timing = out/'setup.json', out/'timing.json'
            device = dict(name='fixture', uuid='example')
            record = fixture()
            controls = {name: dict(kv_bytes=(4 if name == 'Dense512' else 16)*1024**2,
                                   max_probability=.05, variation=.05, graph=1e-5,
                                   changed=.05, ablation=.2) for name in record['order']}
            setup.write_text(json.dumps(dict(device=device, trials=controls)))
            record.update(device=device, setup=sha256(setup.read_bytes()).hexdigest(),
                          seconds=15, summary=check.summarize(record), checks=controls)
            timing.write_text(json.dumps(record))
            result = check.verify(out)
            self.assertEqual(result, json.loads((out/'verified.json').read_text()))
            self.assertEqual(result['timing'], sha256(timing.read_bytes()).hexdigest())
            self.assertEqual(result['setup'], record['setup'])
            tampered = deepcopy(record)
            tampered['rounds'][1]['times']['Cycle2048']['decode'] = [1.]*5
            graph = deepcopy(record)
            graph['checks']['Layer256x2048']['graph'] = .000011
            cache = deepcopy(record)
            cache['checks']['Dense512']['kv_bytes'] *= 2
            for bad in (tampered, graph, cache, record | dict(seconds=121), record | dict(seconds=.01),
                        record | dict(device={}), record | dict(setup='changed'),
                        record | dict(summary=record['summary'] | dict(decision='slower'))):
                timing.write_text(json.dumps(bad))
                with self.assertRaises(AssertionError):
                    check.verify(out)
                self.assertEqual(result, json.loads((out/'verified.json').read_text()))


if __name__ == '__main__':
    unittest.main()
