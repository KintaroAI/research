"""C40. Replay C39 outcomes after changing only the cuts in the primitive stream."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
from pathlib import Path
from random import Random

from discover_groups import Bank, CUTS, compile_links, transform
from recursive_actions import CONTEXTS, expand, test_group

SOURCE = '8a95c894cc64a8d5cc2d2983858a3941767485a24dcd43bfc030bdce80c0dbb5'
ARMS = ('Aligned', 'Recut', 'Flat')
BASELINES = {'Aligned': 'Recursive', 'Flat': 'Flat'}


def dictionary(inherited):
    """Give each possible 2- or 3-step piece a code, keeping the original four."""
    words = (''.join(p) for n in (2, 3) for p in product('AB', repeat=n))
    unused = [word for word in words if word not in inherited.values()]
    return {**inherited, **dict(zip('defhijkl', unused, strict=True))}


def cuts(path, pieces):
    return list(accumulate((len(pieces[c]) for c in path), initial=0))


def histories(paths, pieces, seed):
    codes = {v: k for k, v in pieces.items()}
    rng = Random(4000 + seed)
    recut, flat = [], []
    for path in paths:
        raw = expand(path, pieces)
        sizes = [len(pieces[k]) for k in path]
        rng.shuffle(sizes)
        offsets = accumulate(sizes, initial=0)
        new = ''.join(codes[raw[i:j]] for i, j in pairwise(offsets))
        assert expand(new, pieces) == raw and len(new) == len(path) == 6
        assert sorted(len(pieces[k]) for k in new) == sorted(sizes)
        recut.append(new)
        flat.append(raw)
    return dict(Aligned=paths, Recut=recut, Flat=flat)


def fit(links, paths, hits):
    """One scorer per cue and presentation. No span, target or other presentation."""
    bank = Bank(links, 'Pooled')
    snapshots = {}
    for n, (path, bit) in enumerate(zip(paths, hits, strict=True), 1):
        bank.record(path, bit)
        if n in CUTS:
            snapshots[str(n)] = dict(bank.selection(), strings=len(bank.cache))
    return snapshots


def replay(old):
    pieces = dictionary(old['expansions'])
    links = old['skills'].copy()
    for k, word in pieces.items():
        step = list(compile_links(links, word))
        assert k not in links or step == links[k]
        links[k] = step
    paths = histories([p for p, _ in old['trials']], pieces, old['seed'])
    alphabets = {'Aligned': old['expansions'], 'Flat': 'AB', 'Recut': pieces}
    frozen = json.dumps(links)
    cues = {}
    for name, cue in old['cues'].items():
        stages = {str(n): {} for n in CUTS}
        tests = {}
        for arm, stream in paths.items():
            maps = {k: links[k] for k in alphabets[arm]}
            snapshots = fit(maps, stream, cue['hits'])
            for key, snapshot in snapshots.items():
                stages[key][arm] = snapshot
            winner = snapshots[str(CUTS[-1])]['winner']
            tests[arm] = test_group(links, old['tiles'], winner)
        record = dict(snapshots=stages, tests=tests)
        record.update({k: cue[k] for k in ('hits', 'starts', 'target', 'width')})
        cues[name] = record
    assert json.dumps(links) == frozen
    row = dict(seed=old['seed'], skills=links, expansions=pieces, buttons=old['buttons'],
               trials=old['trials'], tiles=old['tiles'], recut=paths['Recut'], cues=cues)
    # C39 archived tuples as JSON arrays. Check every recorded choice and probe.
    row = json.loads(json.dumps(row))
    for name, cue in row['cues'].items():
        previous = old['cues'][name]
        for arm, original in BASELINES.items():
            for key, stage in cue['snapshots'].items():
                assert stage[arm] == previous['snapshots'][key][original]
            assert cue['tests'][arm] == previous['tests'][original]
    return row


def span_alignment(left, right, recut):
    """Absolute primitive offsets. A surviving span can shift to another token index."""
    if left in recut and right in recut:
        return recut.index(right) - recut.index(left)
    return None


def alignment(row, field='recut'):
    offsets = [(cuts(s, row['expansions']), cuts(r, row['expansions']))
               for (s, _), r in zip(row['trials'], row[field], strict=True)]
    lost = Counter(len(set(a) - set(b)) for a, b in offsets)
    total = Counter(all=0, both=0, width=0)
    successes = total.copy()
    per_cue = {}
    for name, c in row['cues'].items():
        width = c['width']
        spans = Counter(all=0, both=0, width=0)
        good = spans.copy()
        for (a, b), start, hit in zip(offsets, c['starts'], c['hits'], strict=True):
            n = span_alignment(a[start], a[start+width], b)
            delta = dict(all=1, both=int(n is not None), width=int(n == width))
            spans.update(delta)
            if hit:
                good.update(delta)
        total.update(spans)
        successes.update(good)
        per_cue[name] = dict(spans=spans, successes=good)
    return dict(lost=sum(k*v for k, v in lost.items()), unchanged=lost[0], histogram=lost,
                spans=total, successes=successes, cues=per_cue)


def score_group(row, cue, test):
    expected = cue['target']
    route = expand(test['winner'], row['expansions'])
    assert tuple(test['grid']) == compile_links(row['skills'], route)
    scores = {}
    for context in CONTEXTS:
        prefix, suffix = [expand(s, row['expansions']) for s in context.split('g')]
        boards = [transform(tile, prefix+expected, row['buttons']) for tile in row['tiles']]
        answers = [transform(board, suffix, row['buttons']) for board in boards]
        donors = answers[1:] + answers[:1]
        assert all(a != b for a, b in zip(answers, donors, strict=True))
        scores[context] = {
            k: sum(pred[i] == truth for pred, truth in zip(test[context], refs, strict=True))
            for i, (k, refs) in enumerate(zip(('grid','answer','donor'),
                                             (boards, answers, donors), strict=True))}
    return scores


def assess(row, extra_streams=None):
    links = row['skills']
    transfer, half = Counter(), Counter()
    progression = {str(n): Counter() for n in CUTS}
    identified = {str(n): Counter() for n in CUTS}
    paths = [p for p, _ in row['trials']]
    raw = [expand(p, row['expansions']) for p in paths]
    streams = {'Aligned': paths, 'Recut': row['recut'], 'Flat': raw}
    if extra_streams:
        assert streams.keys().isdisjoint(extra_streams)
        streams.update(extra_streams)
    inventory = {arm: Counter(''.join(seq)) for arm, seq in streams.items()}
    cues = {}
    for name, c in row['cues'].items():
        desired = compile_links(links, c['target'])
        for n, stage in c['snapshots'].items():
            for arm, snap in stage.items():
                winner = snap['winner']
                ok = compile_links(links, winner) == desired
                progression[n][arm] += int(ok)
                if arm != 'Flat':
                    identified[n][arm] += int(ok and len(winner) == c['width'])
                    assert snap['windows'] == sum(len(s)*(len(s)+1)//2 for s in streams[arm][:int(n)])
        scores = {}
        single = {}
        for arm, test in c['tests'].items():
            single[arm] = sorted(k for k in inventory[arm] if tuple(links[k]) == desired)
            scores[arm] = score_group(row, c, test)
            count = sum(values['answer'] for ctx, values in scores[arm].items() if ctx != 'gC')
            transfer[arm] += count
            if c['target'] == 'AA':
                half[arm] += count
        cues[name] = dict(target=c['target'], width=c['width'], single=single,
                          final=c['snapshots'][str(CUTS[-1])], scores=scores)
    return dict(seed=row['seed'], transfer=transfer, half=half, progression=progression,
                identified=identified, inventory=inventory, alignment=alignment(row), cues=cues)


def run(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for archive checks')
    raw = (source/'evidence.json').read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError('Expected the C39 evidence archive')
    originals = json.loads(raw)
    rows = [replay(old) for old in originals]
    assert json.loads(raw) == originals
    summary = [assess(row) for row in rows]
    for item in summary:
        for k in ('seed', 'transfer', 'half', 'progression', 'identified', 'inventory'):
            print(k, item[k])
        print('alignment', {k:v for k,v in item['alignment'].items() if k != 'cues'})
        for name, c in item['cues'].items():
            print(name, c['target'], c['width'], {arm:s['winner'] for arm,s in c['final'].items()})
    for metric in ('transfer', 'half'):
        for first, second in pairwise(ARMS):
            leads = [r[metric][first] - r[metric][second] for r in summary]
            print(metric, first, 'minus', second, leads, 'strict lead on both', min(leads) >= 384)
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{sha256((out/k).read_bytes()).hexdigest()}  {k}\n'
                                          for k in ('evidence.json', 'summary.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
