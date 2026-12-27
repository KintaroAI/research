"""F00071. Keep F00069's input statistics and require a full 32-row run."""
import argparse
import json
from pathlib import Path

import numpy as np

import broad_change as bc

text = bc.f60.text
LENGTH = 32
STAGES = (('ordered',), ('shifted', 'shuffle2701', 'shuffle2811', 'shuffle2841',
                         'shuffle2901', 'shuffle2911'))
ARCHIVE = {'summary.json': 'a56161e138eaaeeb58e6617f6e689153cc977133c3ef60aaa9ef3f5249f12e69',
           'scores.npz': '1ce4f26671b32a512e417ab016bb8911cd8658cde7d1673c1784a952ee94b931'}


class Alarm:
    """Use observe(row) once per 129-byte excerpt. first latches at the qualifying update."""
    def __init__(self, rule='All'):
        if rule not in bc.RULES:
            raise ValueError('Expected All or Broad')
        self.rule = rule
        self.base = bc.Alarm()
        self.streak = np.zeros(2, dtype=np.int64)
        self.firsts = [None, None]

    @property
    def t(self):
        return self.base.t

    @property
    def first(self):
        return self.firsts[bc.RULES.index(self.rule)]

    def _advance(self, above):
        for i, hit in enumerate(above):
            self.streak[i] = self.streak[i]+1 if hit else 0
            if self.streak[i] == LENGTH and self.firsts[i] is None:
                self.firsts[i] = self.t

    def observe(self, row):
        """Return this update's context scores. Read .first only after the update."""
        parts = self.base.observe(row)
        if self.t > bc.BURN:
            self._advance(bc.scores(parts) > self.base.threshold)
        return parts


def extended(original):
    """Same training partitions as F00033, extended beyond its original cutoff."""
    raw = text.read('S')
    source = {'S': text.normalize(raw[:len(raw)*9//10].decode()), 'G': text.stories('data03', 0)['G']}
    result, hashes = {}, {}
    for k, data in source.items():
        assert data[:text.TRAIN] == original[k]
        selection = data[1024*128:7296*128+1]
        assert len(selection) == 6272*128+1
        hashes[k] = text.digest(selection)
        values = np.frombuffer(selection, dtype=np.uint8)
        result[k] = np.lib.stride_tricks.sliding_window_view(values, 129)[::128]
        assert result[k].shape == (6272, 129)
    return result, hashes


def get_order(train, name, previous):
    if name == 'shifted':
        source, order = extended(train)
        return source, order, None
    seed = None if name == 'ordered' else int(name.removeprefix('shuffle'))
    source, order = bc.f60.batches(train, seed)
    if seed in (None, 2701, 2811, 2841):
        title = {None:'ordered', 2701:'original'}.get(seed, 'trial'+str(seed))
        old = previous['stages'][title]
        assert order == old['order'] and seed == old['seed']
    return source, order, seed


def combine(source, name, key):
    if name == 'shifted':
        return np.concatenate((source[key[0]][:6144], source[key[1]][6144:]))
    return bc.sequence(source, key)


def outcome(first, control, split):
    if control:
        return 'quiet' if first is None else 'false'
    if first is None:
        return 'missed'
    if first <= split:
        return 'premature'
    if first-LENGTH+1 <= split:
        return 'straddled'
    if first > split+128:
        return 'late'
    return 'detected'


def detect(rows, control):
    alarm = Alarm()
    n = len(rows)
    contexts = np.empty((n, 27))
    streaks = np.empty((n, 2), np.int32)
    for i, row in enumerate(rows):
        contexts[i] = alarm.observe(row)
        streaks[i] = alarm.streak
    assert alarm.first == alarm.firsts[0] and alarm.t == n
    assert np.isfinite(contexts).all() and contexts.min() >= 0
    assert alarm.base.old.sum() == (n-bc.WIDTH)*128 and alarm.base.recent.sum() == 8192
    scores = bc.scores(contexts)
    split = n-128
    result = dict(rows=n, control=control, split=split, chain=text.digest(rows.tobytes()))
    for i, rule in enumerate(bc.RULES):
        r = bc.describe(contexts, scores[:, i], control, alarm.base.first[i], alarm.base.threshold[i])
        counts = streaks[:, i]
        assert (counts[:1024] == 0).all()
        np.testing.assert_array_equal(counts[1024:]>0, scores[1024:, i]>r['limit'])
        first = alarm.firsts[i]
        hits = np.flatnonzero(counts == LENGTH)
        assert first == (int(hits[0])+1 if len(hits) else None)
        reason = outcome(first, control, split)
        result[rule] = dict(instant=r, limit=r['limit'], first=first,
                            start=first-LENGTH+1 if first else None,
                            delay=first-split if not control and first else None,
                            longest_before=int(counts[:n if control else split].max()),
                            longest=int(counts.max()), reason=reason,
                            passed=reason in ('detected','quiet'))
    return result, dict(contexts=contexts, scores=scores, streaks=streaks)


def experiment(args):
    verifying = args.action == 'verify'
    if not verifying:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Use an empty output directory')
    for filename, digest in ARCHIVE.items():
        assert text.digest((args.base/filename).read_bytes()) == digest
    assert text.digest((args.old/'summary.json').read_bytes()) == bc.BASE_SHA256
    old = json.loads((args.old/'summary.json').read_text())
    base = json.loads((args.base/'summary.json').read_text())
    assert text.digest(Path(bc.__file__).read_bytes()) == base['script']
    train, _, metadata = text.corpora()
    assert old['data'] == base['data'] == metadata
    settings = dict(base=ARCHIVE, old=bc.BASE_SHA256, data=metadata,
                    script=text.digest(Path(__file__).read_bytes()), config=base['config'],
                    length=LENGTH, storage={**bc.storage(), 'streak':Alarm().streak.nbytes}, stages={})
    logs = {}
    with np.load(args.base/'scores.npz', allow_pickle=False) as archive:
        for group in STAGES:
            for name in group:
                source, order, seed = get_order(train, name, old)
                results = {}
                for key in ('SG','GS','SS','GG'):
                    rows = combine(source, name, key)
                    tag = name+'-'+key
                    report, values = detect(rows, key[0]==key[1])
                    if name == 'ordered':
                        original = base['stages'][name]['cases'][key]
                        assert original['chain'] == report['chain']
                        for rule in bc.RULES:
                            assert original[rule] == report[rule]['instant']
                        for metric in ('contexts','scores'):
                            assert archive[tag+'-'+metric].tobytes() == values[metric].tobytes()
                    if key[0] == key[1]:
                        other = name+'-'+('SG' if key == 'SS' else 'GS')
                        shared = 6144 if name == 'shifted' else 3008
                        for k, v in values.items():
                            np.testing.assert_array_equal(logs[other+'-'+k][:shared], v[:shared])
                    logs.update({tag+'-'+k:v for k,v in values.items()})
                    results[key] = report
                    print(tag, [(r, report[r]['reason'], report[r]['delay'], report[r]['longest_before'])
                                 for r in bc.RULES], flush=True)
                passed = {rule: all(entry[rule]['passed'] for entry in results.values())
                          for rule in bc.RULES}
                settings['stages'][name] = dict(seed=seed, order=order, cases=results, passed=passed)
            if not any(all(settings['stages'][name]['passed'][r] for name in group)
                       for r in bc.RULES):
                break
    settings['passed'] = {r: len(settings['stages'])==sum(map(len,STAGES)) and
                           all(stage['passed'][r] for stage in settings['stages'].values())
                           for r in bc.RULES}
    settings['recommended'] = next((k for k in bc.RULES if settings['passed'][k]), None)
    if verifying:
        assert json.loads((args.out/'summary.json').read_text()) == settings
        with np.load(args.out/'scores.npz', allow_pickle=False) as saved:
            assert set(saved.files) == set(logs)
            for k, v in logs.items():
                np.testing.assert_array_equal(saved[k], v)
        from check_persistent_change import audit
        audit(train, settings, logs, args.out)
    else:
        bc.f60.te.save_json(args.out, settings)
        np.savez_compressed(args.out/'scores.npz', **logs)
    print('Verified' if verifying else 'Saved', 'decision', settings['passed'],
          settings['recommended'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for name in ('out','base','old'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.action == 'page':
        from persistent_change_page import render
        render(args.out)
    else:
        experiment(args)
