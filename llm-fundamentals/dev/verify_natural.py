"""Read-only F122 CPU verification. Supply TREE FIXED PRIOR BASE SINGLE MAP PAIRED OUT.

Use --compare OUT REPEAT after verifying each run. No F122 generator,
assignment, training or reporting functions are used here.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_absence as absence
import verify_teach as teach
from verify_teach import (END, MID, ORDERS, PROBES, STEPS, archive, digest, identical,
                          load, losses, pin, read)

ARMS = ('Hard', 'Winner', 'Lag', 'Single', 'Source')
DRAW = 1222701
WIDTH = 129
# Preflight digests of the raw arrays before any practice.
PINS = {
    'train': 'a809ba40adb937155928d11f3f5fa4725f07745150ef9cfa0053b602ff3b93fc',
    'tests': '9c4c70cfe9702aa8fe3ac9522ca193ddbf8f4a72d788fb87ac4d4d2b61c533c4',
    'shakespeare': '4e899c56e3e3c5be5502c0bdae36f3f97561fa8d31359a06a0bb532071bb3923',
}


def normalize(text):
    return re.sub('[^a-z]+', ' ', text.lower()).strip().encode('ascii')


def screen(text, starts, blocked, count):
    """Only accepted rows consume new 48-byte windows, including offset 81."""
    selected, omitted, rows = [], [], []
    for pos in starts:
        pos = int(pos)
        assert 0 <= pos <= len(text)-WIDTH and pos % WIDTH == 0
        row = text[pos:pos+WIDTH]
        pieces = {row[j:j+48] for j in range(WIDTH-47)}
        if blocked.isdisjoint(pieces):
            blocked.update(pieces)
            selected.append(pos)
            rows.append(row)
            if len(rows) == count:
                break
        else:
            omitted.append(pos)
    assert len(rows) == count
    return np.frombuffer(b''.join(rows), np.uint8).reshape(count, WIDTH), selected, omitted


def shakespeare(tree, fixed, prior, base, train, test):
    """Replay exclusions over concatenated archives and over each new passage."""
    absence.manifest(tree, absence.MANIFEST, ['pg100.txt', 'data.json'])
    pin(prior/'data.npz', read(base/'data.json')['base']['data.npz'])
    _, retained, blocked = absence.history(tree, fixed, prior)
    identical(test[:2560], retained, 'F107 tests')
    small = normalize(absence.mt.read('S').decode())
    for text in (small, train.tobytes(), test.tobytes()):
        blocked.update(text[i:i+48] for i in range(len(text)-47))
    raw = (tree/'pg100.txt').read_text(encoding='utf-8')
    book = normalize(raw[raw.index('From fairest creatures'):raw.index('*** END OF THE PROJECT')])
    assert sha256(book).hexdigest() == read(tree/'data.json')['S']['body']
    positions = np.random.default_rng(DRAW).permutation(len(book)//WIDTH)*WIDTH
    return screen(book, positions, blocked, 2048+PROBES)


def rebuild(tree, fixed, prior, base, previous, paired):
    """First regenerate F121, then independently interleave unmodified story bytes."""
    pin(previous/'summary.json', teach.F120)
    record = read(previous/'summary.json')
    material = np.load(previous/'material.npy')
    common, hashes = teach.inputs(base, record, material, paired)
    flags = common['reverse']
    indices = read(paired/'data.json')['indices']
    with np.load(base/'data.npz') as z:
        train, tests = z['train'], z['test']
    stories = train[indices]
    held = tests[2560+teach.progress.PAIRED]
    assert stories[~flags].tobytes() == common['train'][~flags].tobytes().translate(teach.SWAP)
    assert held.tobytes() == common['tests'][:PROBES].tobytes().translate(teach.SWAP)
    plays, starts, omitted = shakespeare(tree, fixed, prior, base, train, tests)
    stories[flags] = plays[:2048]
    probes = np.concatenate([held, plays[2048:]], axis=0)
    data = dict(train=stories, tests=probes, shakespeare=flags)
    assert {k: digest(v) for k, v in data.items()} == PINS
    info = dict(seed=DRAW, indices=indices, starts=starts, omitted=omitted, sha256=PINS)
    print('Matched F121 schedule, story rows and probes, verified', len(starts),
          'Shakespeare passages and', len(omitted), '48-byte exclusions', flush=True)
    return data, info, record, material, hashes


def checked_data(folder, expected, info):
    actual = archive(folder/'data.npz')
    assert set(actual) == set(expected) == set(PINS)
    for name in expected:
        identical(actual[name], expected[name], name)
    assert json.dumps(read(folder/'data.json'), sort_keys=True, allow_nan=False) == json.dumps(info, sort_keys=True)


def assignments(arm, raw, cutoff, flags, hard):
    """Only Source is assigned from the evaluator's source bit."""
    assert raw.shape == (len(flags), 128, 1 if arm == 'Single' else 2)
    if arm == 'Source':
        return flags.astype(np.uint8)
    return teach.assignments(arm, raw, cutoff, hard)


def periods(flags):
    assert flags.shape == (END,) and flags.dtype == bool
    ids = np.arange(END)
    plays = ids[flags]
    assert plays.shape == (2048,) and plays[-1] < MID
    return {'story': ids[(ids < MID) & ~flags], 'play': plays, 'mix': ids[:MID], 'return': ids[MID:],
            'first': ids[MID:MID+256], 'last': ids[-256:], 'early_play': plays[:256], 'late_play': plays[-256:]}


def resident_bytes(children):
    """Charge all copies' parameters and both Adam moments, even if never updated."""
    size = 0
    for child in children:
        for weight, state in zip(child['model'].values(), child['opt']['state'].values(), strict=True):
            for tensor in (weight, state['exp_avg'], state['exp_avg_sq']):
                size += tensor.numel()*tensor.element_size()
    return size


def measure(raw, held, writes, flags, size):
    regions = periods(flags)
    live = teach.measurements(raw, regions, writes)
    tests = {'story': np.arange(PROBES), 'play': np.arange(PROBES, 2*PROBES)}
    probes = {str(n): teach.measurements(held[n], tests) for n in STEPS}
    counts = np.bincount(writes, minlength=2)
    assert counts.shape == (2,) and counts.sum() == END
    assert size == raw.shape[2]*562176*12
    cost = dict(targets=raw.size, bytes=size, first=int(counts[0]), second=int(counts[1]))
    return dict(online=live, probes=probes, cost=cost)


def gates(arms):
    """Independently test acquisition, absolute retention and all reference margins."""
    result = {}
    for key, other in [('Winner', 'Hard'), ('Hard', 'Winner')]:
        def story(n):
            return arms[key]['probes'][str(n)]['story']['pair']

        def play(n):
            return arms[key]['probes'][str(n)]['play']['pair']

        def leads(reference):
            ref = arms[reference]['probes'][str(END)]
            return play(END) <= ref['play']['pair']-.03 and story(END) <= ref['story']['pair']+.03

        def within(reference):
            ref = arms[reference]
            test = ref['probes'][str(END)]
            return (play(END) <= test['play']['pair']+.03 and story(END) <= test['story']['pair']+.03
                    and all(arms[key]['online'][s]['pair'] <= ref['online'][s]['pair']+.03
                            for s in ('mix', 'story', 'play', 'return')))

        acquire = play(MID) <= play(0)-.03
        ordinary = all(story(n) <= story(0)+.03 for n in (MID, END))
        retain = play(END) <= play(MID)+.03
        passed = all((acquire, ordinary, retain))
        advantage = (leads(other) or
                     arms[key]['online']['play']['pair'] <= arms[other]['online']['play']['pair']-.03)
        result[key] = dict(acquire=acquire, story=ordinary, retain=retain,
                           split=passed and within('Single') and leads('Single'),
                           targeting=passed and leads('Lag'), source=within('Source'),
                           prefer=passed and within(other) and advantage)
    return result


def stamps(initial, updates, marks, probes):
    """Verify inherited copies, write clocks and state stability during inactivity."""
    count = probes[0].shape[-1]
    teach.clocks(initial, updates, marks, count, probes)
    for left, right in zip(STEPS, STEPS[1:]):
        for j in range(count):
            changed = bool((updates[left:right] == j).any())
            for key in ('models', 'optimizers'):
                assert (marks[str(left)][key][j] != marks[str(right)][key][j]) == changed, (left, right, j, key)


def audit_order(root, order, data, start, sources):
    initial, cutoff = start[:2]
    flags = data['shakespeare']
    arms, traces = {}, {}
    hard = None
    for arm in ARMS:
        folder = root/order/arm
        manifest = teach.marks(folder, order, arm)
        assert set(manifest) == {'threshold', 'source', 'torch', 'order', 'arm', 'fingerprints'}
        teach.check(manifest['threshold'], cutoff, str(folder))
        sources.add((manifest['source'], manifest['torch']))
        copies = 1 if arm == 'Single' else 2
        raw = losses(np.load(folder/'online.npy'), (END, 128, copies))
        chosen = np.load(folder/'choices.npy')
        decisions = assignments(arm, raw, cutoff, flags, hard)
        identical(chosen, decisions, (order, arm, 'updates'))
        if arm == 'Hard':
            hard = decisions
        if arm == 'Lag':
            # The last Hard update falls outside the shifted horizon.
            assert int(chosen.sum()) == int(hard.sum())-int(hard[-1])
        held = {n: losses(np.load(folder/f'test_{n:05}.npy'), (2*PROBES, 128, copies)) for n in STEPS}
        marks = manifest['fingerprints']
        stamps(initial, chosen, marks, held)
        # Both sources appear in the checkpoint-adjacent online rows. No alphabet map.
        teach.samples(folder, data['train'], data['tests'], raw, held)
        for j in range(copies):
            traces[arm, j] = dict(updates=chosen == j, raw=raw[:, :, j],
                                  stamps={n: teach.one(marks[str(n)], j) for n in STEPS},
                                  probes={n: held[n][:, :, j] for n in STEPS})
        size = resident_bytes(load(folder/'00000.pt'))
        arms[arm] = measure(raw, held, chosen, flags, size)
        print(order, arm, 'verified choices, clocks, FP64 samples. Second writes',
              int(chosen.sum()), 'live targets', raw.size, 'probe targets',
              sum(v.size for v in held.values()), flush=True)
    teach.common_history(traces)
    return dict(arms=arms, gates=gates(arms))


def verify(tree, fixed, prior, base, single, previous, paired, out):
    data, info, record, material, hashes = rebuild(tree, fixed, prior, base, previous, paired)
    checked_data(out, data, info)
    summary = read(out/'summary.json')
    assert set(summary) == set(ORDERS)
    sources = set()
    for order in ORDERS:
        start = teach.inherited(single, previous, record, material, hashes, order)
        measured = audit_order(out, order, data, start, sources)
        teach.progress.exact_fields(summary[order], measured, order)
        print(order, 'verified initial states, calibration, all periods, costs and gates', measured['gates'])
    assert len(sources) == 1
    viewer = out/'comparison.html'
    if viewer.exists():
        choices = {o: {a: ''.join(str(v) for v in np.load(out/o/a/'choices.npy')) for a in ARMS} for o in ORDERS}
        payload = dict(result=summary, choices=choices, kinds=''.join('1' if x else '0' for x in data['shakespeare']))
        assert viewer.read_text().count(json.dumps(payload, allow_nan=False)) == 1
        print('Viewer embeds the checked summary, all decisions and source labels.')


def same_data(left, right):
    a, b = archive(left/'data.npz'), archive(right/'data.npz')
    assert set(a) == set(b) == set(PINS)
    for name in a:
        identical(a[name], b[name], name)
    assert (left/'data.json').read_bytes() == (right/'data.json').read_bytes()


def compare(left, right):
    """Compare two verified archives, allowing different commits and container metadata."""
    assert left.resolve() != right.resolve()
    same_data(left, right)
    revisions = [set(), set()]
    for order in ORDERS:
        for arm in ARMS:
            folders = (left/order/arm, right/order/arm)
            states = []
            for i, folder in enumerate(folders):
                state = teach.marks(folder, order, arm)
                revisions[i].add(state.pop('source'))
                states.append(json.dumps(state, sort_keys=True, allow_nan=False))
            assert states[0] == states[1], (order, arm, 'logical states')
            for path in folders[0].glob('*.npy'):
                identical(np.load(path), np.load(folders[1]/path.name), path)
            print(order, arm, 'all model and optimizer fingerprints, arrays and metadata match', flush=True)
    assert all(len(s) == 1 for s in revisions)
    assert (left/'summary.json').read_bytes() == (right/'summary.json').read_bytes()
    print('Identical data and summary. Only source revision may differ in logical states.')


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions to verify results')
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    if len(args.paths) != (2 if args.compare else 8):
        parser.error('Supply TREE FIXED PRIOR BASE SINGLE MAP PAIRED OUT or --compare OUT REPEAT')
    (compare if args.compare else verify)(*args.paths)


if __name__ == '__main__':
    main()
