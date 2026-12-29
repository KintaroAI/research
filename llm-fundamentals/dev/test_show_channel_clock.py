"""Synthetic F173 display fixtures. No training, browser or dataset required."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import show_channel_clock as page
from show_channel_stories import UNIFORMS


def row(arm, seed, score, steps=20000, seconds=742.):
    curve = [dict(step=n, seconds=seconds*n/steps, bpb=b, accuracy=a)
             for n, b, a in [(0, 9., .01), (4000, 1.3, .7), (steps, score+.01, .79)]]
    return dict(arm=arm, seed=seed, width=2048, initial=f'{arm}-{seed}', parameters=123,
                status='complete', targets=steps*2048, step=steps, seconds=seconds, history=curve,
                checkpoint=f'{arm}-{seed}-{steps}', report=dict(bpb=score, accuracy=.8))


def contrast(left, right, limit, fits, verdict):
    gaps = [fits[f'{left}-{s}']['report']['bpb']-fits[f'{right}-{s}']['report']['bpb']
            for s in page.SEEDS]
    return dict(left=left, right=right, limit=limit, gaps=gaps, seeds=list(page.SEEDS), verdict=verdict)


def fixtures():
    scores = dict(Dense=.75, Cycle=.9, Butterfly=.85, Fixed=1.05)
    baseline = {f'{a}-{s}': row(a, s, v, seconds=742. if a == 'Dense' else 190.)
                for a, v in scores.items() for s in page.SEEDS}
    ref = dict(width=2048, fits=baseline, complete=True, dense_ok=True, verdict='fail',
               training_seconds=sum(r['seconds'] for r in baseline.values()), device={'gpu': 1},
               contrasts={a: contrast(a, 'Dense', .05, baseline, 'fail')
                          for a in ['Cycle', 'Butterfly', 'Fixed']})
    ref['contrasts']['Cycle-Fixed'] = contrast('Cycle', 'Fixed', -.01, baseline, 'pass')
    fits = {}
    for seed in page.SEEDS:
        fits[f'Dense-{seed}'] = deepcopy(baseline[f'Dense-{seed}'])
        fits[f'Cycle-{seed}'] = row('Cycle', seed, .8, 77777)
        fits[f'Butterfly-{seed}'] = row('Butterfly', seed, .74 if seed == 1461 else .81, 47001)
    run = dict(width=2048, fits=fits, missing=[], training_seconds=4*742., device=ref['device'],
               contrasts=dict(Cycle=contrast('Cycle', 'Dense', .05, fits, 'pass'),
                              Butterfly=contrast('Butterfly', 'Dense', .05, fits, 'inconclusive')))
    return run, ref


class TestCurves(unittest.TestCase):
    def setUp(self):
        self.run, self.ref = fixtures()

    def test_exact_margin_and_split(self):
        # 0.8 - 0.75 exceeds 0.05 after rounding. Compare with Dense + margin.
        page.check_clock(self.run, self.ref)
        self.run['contrasts']['Butterfly']['verdict'] = 'pass'
        with self.assertRaisesRegex(ValueError, 'equal-time result'):
            page.check_clock(self.run, self.ref)

    def test_changed_control(self):
        self.run['fits']['Dense-1461']['checkpoint'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Changed control'):
            page.check_clock(self.run, self.ref)

    def test_time_mismatch(self):
        fit = self.run['fits']['Cycle-1461']
        fit['seconds'] += 1
        fit['history'][-1]['seconds'] += 1
        self.run['training_seconds'] += 1
        with self.assertRaisesRegex(ValueError, 'equal-time result'):
            page.check_clock(self.run, self.ref)

    def test_unordered_observations(self):
        self.run['fits']['Cycle-1462']['history'][1]['seconds'] = 0
        with self.assertRaisesRegex(ValueError, 'Unordered'):
            page.check_clock(self.run, self.ref)

    def test_missing_is_inconclusive(self):
        self.run['fits'].pop('Cycle-1461')
        self.run['missing'] = ['Cycle-1461']
        self.run['training_seconds'] -= 742.
        self.run['contrasts']['Cycle']['gaps'][0] = None
        with self.assertRaisesRegex(ValueError, 'equal-time result'):
            page.check_clock(self.run, self.ref)
        self.run['contrasts']['Cycle']['verdict'] = 'inconclusive'
        page.check_clock(self.run, self.ref)

    def test_page_rejects_corrupt_samples_and_escapes_untrusted_text(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(page, 'HERE', Path(tmp)):
            out, prior = Path(tmp)/'clock', Path(tmp)/'baseline'
            out.mkdir()
            (prior/'2048').mkdir(parents=True)
            payload = b'</script><script>bad()</script>'.ljust(192)
            rows = [dict(prompt=p, n=192, seed=16600+i, hex=payload.hex(),
                         continuation=payload.decode(), sha256=sha256(payload).hexdigest())
                    for i, p in enumerate(page.PROMPTS)]
            for source in ('channel_samples.py', 'channel_clock_samples.py'):
                (Path(tmp)/source).write_text(source)
            for root, group, target in [(prior, self.ref, prior/'2048'), (out, self.run, out)]:
                record = dict(setup=root.name, held_targets=page.COUNTS)
                if root == prior:
                    record['widths'] = {'2048': group}
                else:
                    record.update(group, prior=page.digest(prior/'verified.json'))
                (root/'verified.json').write_text(json.dumps(record))
                samples = dict(setup=root.name, width=2048, device=group['device'], uniforms=UNIFORMS,
                               temperature=.8, max_bytes=192, skipped={},
                               verified=page.digest(root/'verified.json'),
                               driver=page.digest(Path(tmp)/'channel_clock_samples.py'),
                               sampler=page.digest(Path(tmp)/'channel_samples.py'),
                               fits={k: dict(sha=f['checkpoint'], max_error=0, replayed=768, rows=rows)
                                     for k, f in group['fits'].items()})
                (target/'samples.json').write_text(json.dumps(samples))
            html = page.render(out, prior).read_text()
            self.assertNotIn(payload.decode(), html)
            self.assertIn(r'\u003c/script>', html)
            self.assertNotIn('RECORDS_HERE', html)
            record = page.load(out, prior)['clock']['Cycle-1461']
            self.assertEqual(record['report']['bpb'], .8)
            self.assertEqual(record['history'][-1]['bpb'], .81)
            (out/'samples.json').write_text(json.dumps(dict(samples, verified='wrong')))
            with self.assertRaisesRegex(ValueError, 'Wrong verification record'):
                page.load(out, prior)
            samples['fits']['Cycle-1462']['rows'][0]['continuation'] = 'altered'
            (out/'samples.json').write_text(json.dumps(samples))
            with self.assertRaisesRegex(ValueError, 'Corrupt sample'):
                page.render(out, prior)


if __name__ == '__main__':
    unittest.main()
