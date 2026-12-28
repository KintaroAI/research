"""C62. Score readout rules on fixed C60 slot histories and two independent draws."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from gzip import compress
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from discover_groups import CONTEXTS, CUTS, evaluate, transform
from early_admission import SAMPLE, SCHEDULES, SOURCE, analyze, checked, fresh
from limited_memory import permutation
from vote_age_page import page


C60 = {
    'evidence.json': 'dcd71920498dc8663663476da062ee1c8c9472fc2e5701a246e49d3c9fd11ae5',
    'summary.json': '838fa8c13cb7eaef10a13bdc6fcafd93e36a79fccc8d173a53936dc253df3fb8',
}
RULES = ('Ordinary', 'Mature', 'Mask')
AGE = 64


def choices(block):
    """Use resident information only. A uniform mask keeps the same number as Mature."""
    slots = block['slots']
    def rank(i):
        word, *_, score = slots[i]
        return -score, len(word), word
    all_ids = range(len(slots))
    old = [i for i in all_ids if slots[i][1] >= AGE]
    ordinary = min(all_ids, key=rank)
    assert ordinary == block['best'] and slots[ordinary][0] == block['winner']
    mature = min(old, key=rank) if old else ordinary
    size = len(old) or len(slots)
    masks = [slots[min(group, key=rank)][0] for group in combinations(all_ids, size)]
    assert len(masks) in (1, 4, 6)
    return dict(Ordinary=slots[ordinary][0], Mature=slots[mature][0], Mask=masks,
                original_age=slots[ordinary][1], chosen_age=slots[mature][1],
                slots=len(slots), eligible=len(old))


def frozen(base, target, word, outputs):
    """Reuse only predictions for an identical spelling on the same links and probe tiles."""
    skills, tiles, buttons = base['skills'], base['tiles'], base['buttons']
    if word not in outputs:
        outputs[word] = evaluate(skills, tiles, word)
    test = outputs[word]
    counts = Counter()
    for context in CONTEXTS:
        left, right = context.split('g')
        boards = [transform(x, left+target, buttons) for x in tiles]
        expected = [transform(board, right, buttons) for board in boards]
        swapped = expected[1:] + expected[:1]
        for (out, answer, donor), board, goal, alt in zip(test[context], boards, expected,
                                                          swapped, strict=True):
            counts[context] += answer == goal
            counts['board'] += out == board
            counts['donor'] += donor == alt
    counts['transfer'] = counts['BgC'] + counts['gAC']
    counts['credit'] = counts['transfer'] if word == target else 0
    counts['exact'] = int(word == target)
    counts['effect'] = int(permutation(skills, word) == permutation(skills, target))
    counts['aligned'] = int(len(word) == len(target) and counts['effect'])
    if word == target:
        assert counts['transfer'] == 384 and counts['gC'] == 192
        assert counts['board'] == counts['donor'] == 576
    return dict(counts)


def paired(history, target, stored):
    """Compare literal successes on the same tests, including missed first wins."""
    first = dict(Ordinary=None, Mature=None)
    lost_vote = dict(Ordinary=0, Mature=0)
    previous = set()
    gains = losses = delayed = 0
    for t, (row, present) in enumerate(zip(history, stored, strict=True), 1):
        now = {k for k in first if row[k] == target}
        for rule in now:
            if first[rule] is None:
                first[rule] = t*SAMPLE
        for rule in previous-now:
            lost_vote[rule] += int(present)
        gains += now == {'Mature'}
        losses += now == {'Ordinary'}
        delayed += now == {'Ordinary'} and first['Mature'] is None
        previous = now
    return dict(first=first, gains=gains, losses=losses, delayed=delayed, lost_vote=lost_vote)


def combine(samples):
    """Compute expected scores over masks. Each subset count divides 12."""
    result = {k: Counter() for k in RULES}
    for row, scores in samples:
        for k in ('Ordinary', 'Mature'):
            result[k].update(scores[row[k]])
        weights = Counter(row['Mask'])
        for word, n in weights.items():
            for metric, value in scores[word].items():
                result['Mask'][metric] += value * n * (12 // len(row['Mask']))
    result['Mask'] = {k: n/12 for k, n in result['Mask'].items()}
    return result


def decision(scores, last):
    m, o, control = (scores[k] for k in ('Mature', 'Ordinary', 'Mask'))
    gain = m['credit'] > max(o['credit'], control['credit']) and m['transfer'] >= o['transfer']
    end = all(last['Mature'][k] >= last['Ordinary'][k] for k in ('credit','transfer'))
    return gain and end


def aggregate(cues, arm):
    runs = [c['arms'][arm] for c in cues.values()]
    samples = [(r, c['scores']) for c in cues.values() for r in c['arms'][arm]['history']]
    scores = combine(samples)
    tests = {str(t): combine([(c['arms'][arm]['history'][t//SAMPLE-1], c['scores'])
                              for c in cues.values()]) for t in CUTS}
    transitions = {k: sum(r[k] for r in runs) for k in ('gains', 'losses', 'delayed')}
    losses = {k: sum(r['lost_vote'][k] for r in runs) for k in ('Ordinary', 'Mature')}
    assert scores['Mature']['credit']-scores['Ordinary']['credit'] == (
        transitions['gains']-transitions['losses'])*384
    return dict(scores=scores, tests=tests, **transitions, lost_vote=losses,
                checks=sum(r['slots'] for r, _ in samples),
                candidates=sum(r['eligible'] or r['slots'] for r, _ in samples),
                masks=sum(len(r['Mask']) for r, _ in samples),
                fallback=sum(not r['eligible'] for r, _ in samples),
                passed=decision(scores, tests['1280']))


def compare(base, trace, reference, outputs):
    seed = trace['seed']
    assert seed == reference['seed'] and seed%2 == base['seed']
    cues = {}
    for name, data in trace['cues'].items():
        target = base['cues'][name]['target']
        control = reference['cues'][name]
        assert target == control['target']
        arms, scores = {}, {}
        for arm in SCHEDULES:
            blocks = data['rules'][arm]['blocks']
            history = [choices(block) for block in blocks]
            assert len(history) == 80
            for row in history:
                for word in [row['Ordinary'], row['Mature'], *row['Mask']]:
                    if word not in scores:
                        scores[word] = frozen(base, target, word, outputs)
                if arm == 'Full':
                    assert row['Ordinary'] == row['Mature'] and row['Mask'] == [row['Ordinary']]
            ref = control['rules'][arm]
            for t in CUTS:
                original = ref['snapshots'][str(t)]
                word = history[t//SAMPLE-1]['Ordinary']
                assert word == original['word'] and scores[word]['aligned'] == original['recovered']
                assert original['scores'].items() <= scores[word].items()
            stored = [s != 'absent' for s in ref['status']]
            arms[arm] = dict(history=history, **paired(history, target, stored))
        cues[name] = dict(target=target, arms=arms, scores=scores)
    return dict(seed=seed, cues=cues, arms={a: aggregate(cues, a) for a in SCHEDULES})


def new_stream(base):
    return analyze(fresh(base, base['seed']+4), None, None)


def packed(data):
    return json.dumps(data, separators=(',', ':'), allow_nan=False).encode()


def run(source, control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    bases = checked(source/'evidence.json', SOURCE)
    traces, references = [checked(control/k, v) for k, v in C60.items()]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        new = list(pool.map(new_stream, bases))
    (out/'fresh.json.gz').write_bytes(compress(packed(new), mtime=0))
    for trace, reference in new:
        traces.append(trace)
        references.append(reference)
    assert [r['seed'] for r in traces] == list(range(6))
    before = sha256(packed(traces)).digest()
    outputs, summary = [{}, {}], []
    for seed, (trace, ref) in enumerate(zip(traces, references, strict=True)):
        row = compare(bases[seed%2], trace, ref, outputs[seed%2])
        summary.append(row)
        for arm, totals in row['arms'].items():
            print(seed, arm, 'credit and transfer', [(s['credit'], s['transfer'])
                  for s in totals['scores'].values()], 'gains/losses', totals['gains'],
                  totals['losses'], 'delayed', totals['delayed'], 'lost votes', totals['lost_vote'],
                  'passed', totals['passed'], flush=True)
    assert before == sha256(packed(traces)).digest()
    print('Adopt on Early', all(row['arms']['Early']['passed'] for row in summary))
    (out/'functions.json.gz').write_bytes(compress(packed(outputs), mtime=0))
    (out/'summary.json').write_bytes(packed(summary)+b'\n')
    (out/'comparison.html').write_text(page(summary))
    with (out/'SHA256SUMS').open('x') as manifest:
        for name in ('fresh.json.gz', 'functions.json.gz', 'summary.json', 'comparison.html'):
            print(sha256((out/name).read_bytes()).hexdigest(), ' '+name, file=manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'control', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
