"""F133 read-only CPU audit. Use PRIOR OUT, or --compare OUT REPEAT after both audits.

Replay selection from the original shards and alarms from uninterrupted forecasts.
No F133 fitting, data generation, detector or scoring imports.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from verify_first_play import PINS, SEEDS
from verify_protect import (Model, archive, digest, fingerprint, identical, load, losses,
                            read, sample)

N, TRIALS, OFFSET = 16384, 12, 4068
STEPS = (4068, 4196, 12260, 16384)
KINDS = ('Plain', 'Gradual')
OPENING = {
    '02': ('ec8e757f52773bf7294e8558482191d51c7d9d1fe5547d977cbe2eac47c690ce',
           'a90779a4d9d03e324b3722d33df8cdeffb5b833c0512527efe7b5a76ffca8b85'),
    '03': ('f51d454edd8138374bc24c5b1ed09198f1d291118a75b0ae2315f1a81e9577b0',
           '34f8a79292784b414a48fc2366f597fc6c906e6960b788ba55562abd88cd4c29'),
}
SHARDS = (
    'fac43c8bc11e6eb47fe689be299b94804e09840fe8e50e4036f955b7ce71dac4',
    '7928b0c108b48160627509bfadb282cf6edbdbeff804daf4a03fe68e407fbb89',
    '00f60f559c3ad1f233bc92b4a6c457555dc4764721cc7ca4938748cc6a746ade',
    '59342e8ad2467ff74b9cedf6bc037fcb6ae80b145254d23575308ec840cb13ef',
    'f9b48ed1802e1ded06b0cb0c0d42b55a821f35a0ebaf4b63d114c25bf4b9bb94',
    '987a64878139d8daae6df56c9056d477f58edcf993d42c2c2d145c4ae7f335fa',
    '8c0cdcb2a12095ec92af107e4cf812a2d05fdc0145dca6c95ba44b4177fa3d57',
    'daedfc6a899da434010856a43f1b2ab5847489c67584d7dfa41096f692abb4cb',
)


def starts(prior):
    result = {}
    for key, (model, optimizer) in OPENING.items():
        folder = prior/'initial'/key/'Early'/'Single'
        info = read(folder/'state.json')
        snap = load(folder/'00000.pt')
        assert info['seed'] == SEEDS[key]
        expected = dict(steps=[32768], models=[model], optimizers=[optimizer])
        assert fingerprint(snap) == expected == info['fingerprints']['0'], key
        result[SEEDS[key]] = snap[0]['model']
    return result


def stories(old, out):
    """Walk candidates in source order, then check the addresses after shuffling."""
    used = set()
    for name in ('pretrain', 'tests', 'Control', 'Fresh'):
        for line in map(bytes, old[name]):
            used.update(line[j:j+48] for j in range(82))
    rng = np.random.Generator(np.random.PCG64(1332701))
    addresses = np.empty((TRIALS*N, 3), np.int32)
    rows = np.empty((TRIALS*N, 129), np.uint8)
    count = rejected = 0
    base = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data'
    for shard, pin in enumerate(SHARDS, start=10):
        blob = (base/f'data{shard}.json').read_bytes()
        assert sha256(blob).hexdigest() == pin, shard
        if count == len(rows):
            continue
        for pos, record in enumerate(json.loads(blob)):
            if record['source'] != 'GPT-3.5':
                continue
            text = re.sub('[^a-z]+', ' ', record['story'].lower()).strip().encode('ascii')
            if len(text) < 129:
                continue
            begin = int(rng.integers(0, len(text)-129, endpoint=True))
            row = text[begin:begin+129]
            windows = [row[j-48:j] for j in range(48, 130)]
            if any(piece in used for piece in windows):
                rejected += 1
                continue
            # Duplicates within this same excerpt are permissible.
            used.update(windows)
            addresses[count] = shard, pos, begin
            rows[count] = np.frombuffer(row, dtype=np.uint8)
            count += 1
            if count == len(rows):
                break
        print('Shard', shard, count, 'accepted,', rejected, 'excluded', flush=True)
    assert count == TRIALS*N
    del used
    order = np.arange(count)
    rng.shuffle(order)
    identical(addresses[order], np.load(out/'addresses.npy'), 'shuffled story addresses')
    return rows[order].reshape(TRIALS, N, 129), rejected


def inputs(prior, out):
    old = archive(prior/'data.npz')
    assert read(prior/'data.json') == dict(sha256=PINS, seeds=SEEDS)
    assert {k:digest(a) for k,a in old.items()} == PINS
    assert old['pretrain'].shape == (32768, 129) and old['tests'].shape == (1012, 129)
    assert old['Fresh'].shape == old['Control'].shape == (N, 129)
    assert all(old[k].dtype == np.uint8 for k in old if k != 'fresh_labels')
    changed = np.flatnonzero((old['Fresh'] != old['Control']).any(axis=1))
    np.testing.assert_array_equal(changed, OFFSET+np.flatnonzero(old['fresh_labels']))
    assert len(changed) == 2048 and changed[-1] < OFFSET+8192
    plays = old['Fresh'][changed]
    corpus = {bytes(x):int(i) for i,x in zip(changed, plays, strict=True)}
    assert len(corpus) == 2048
    plain, rejected = stories(old, out)
    streams, hashes = {}, {}
    for trial in range(TRIALS):
        draw = np.random.default_rng(1332800+trial)
        selected = []
        for b, amount in enumerate((32, 96, 160, 224, 288, 352, 416, 480)):
            selected.extend((OFFSET+1024*b+draw.choice(1024, amount, replace=False)).tolist())
        slots = np.sort(selected)
        shuffled = changed.copy()
        draw.shuffle(shuffled)
        for kind in KINDS:
            name = f'{trial:02}-{kind}'
            x = np.load(out/(name+'.npy'))
            assert x.dtype == np.uint8 and x.shape == (N, 129)
            if kind == 'Plain':
                identical(x, plain[trial], name)
            else:
                # Exact complement equality and the permuted F128 source row IDs.
                np.testing.assert_array_equal(np.flatnonzero((x != plain[trial]).any(axis=1)), slots)
                np.testing.assert_array_equal([corpus[bytes(row)] for row in x[slots]], shuffled)
            hashes[name] = digest(x)
            streams[name] = x
    assert read(out/'data.json') == dict(hashes=hashes, rejected=rejected)
    print('Verified 196608 new stories, 48-byte exclusions and 12 F128 permutations.', flush=True)
    return streams


def scan(raw, changes):
    """Test both horizons against a common preceding baseline. IDs are one-based."""
    prefix = raw[:, :32].sum(axis=1, dtype=float)/32/np.log(2)
    tail = raw[:, 32:].sum(axis=1, dtype=float)/96/np.log(2)
    hard, rolling = [], []
    # Each block contains disjoint decisions with overlapping 256-row baselines.
    for lo in range(256, len(raw), 512):
        i = np.arange(lo, min(lo+512, len(raw)))
        prior = i[:, None]-np.arange(256, 0, -1)
        a, b = prefix[prior], tail[prior]
        mean, sd = b.mean(axis=1), b.std(axis=1, ddof=1)
        mask = (tail[i] > mean+3*sd) & (prefix[i] > a.mean(axis=1)+3*a.std(axis=1, ddof=1))
        hard.extend((i[mask]+1).tolist())
        j = i[i+32 <= len(raw)]
        recent = tail[j[:, None]+np.arange(32)].mean(axis=1)
        high = recent > mean[:len(j)]+5*np.sqrt(1/32+1/256)*sd[:len(j)]
        rolling.extend((j[high]+32).tolist())
    pair = next(([x,y] for x,y in zip(hard, hard[1:]) if y-x < 128), [])
    ids = (np.flatnonzero(changes)+1).tolist()
    row = dict(twice=pair[-1] if pair else None, rolling=rolling[0] if rolling else None,
               pair=pair, true=len(set(pair).intersection(ids)), hard=len(hard),
               first=ids[0] if ids else None, early=sum(t <= OFFSET+128 for t in ids),
               eighth=ids[7] if ids else None)
    info = dict(hard=hard, early=[t for t in ids if t <= OFFSET+1024],
                parts={str(t):[float(prefix[t-1]), float(tail[t-1])] for t in hard})
    return row, info


def totals(cases, rule):
    false, eligible = [], 0
    early = opportunities = eighth = block = 0
    for trial in range(TRIALS):
        key = f'{trial:02}-Plain'
        if cases[key][rule] is not None:
            false.append(key)
        case = cases[f'{trial:02}-Gradual']
        can = case['early'] >= 2
        opportunities += can
        at = case[rule]
        if at is None or at < case['first']:
            continue
        early += at <= OFFSET+128
        eligible += can and at <= OFFSET+128
        eighth += at <= case['eighth']
        block += at <= OFFSET+1024
    return dict(false=false, early=early, opportunities=opportunities, eligible=eligible,
                by_eighth=eighth, by_block=block, passed=not false and early == TRIALS)


def inspect(folder, trial, rows, initial, versions):
    meta = read(folder/'state.json')
    seed = 2702+trial%2
    assert meta['seed'] == seed and meta['trial'] == trial
    assert re.fullmatch('[0-9a-f]{40}', meta['source'])
    versions.add((meta['source'],meta['torch']))
    assert {p.name for p in folder.glob('*.pt')} == {f'{n:05}.pt' for n in STEPS}
    raw = losses(np.load(folder/'loss.npy'), (N,128))
    net = Model(200,0).double().eval()
    net.load_state_dict(initial[seed])
    sample(net, rows[:1], raw[:1], folder.name+' initial')
    stamps = {}
    for n in STEPS:
        state = load(folder/f'{n:05}.pt')
        stamp = stamps[str(n)] = fingerprint(state)
        assert stamp['steps'] == [32768+n], (folder,n)
        # At the endpoint there is no next prediction to sample.
        if n < N:
            net.load_state_dict(state[0]['model'])
            sample(net, rows[n:n+1], raw[n:n+1], f'{folder.name} after {n}')
    assert stamps == meta['stamps'], folder
    for group in ('models','optimizers'):
        assert len({s[group][0] for s in stamps.values()}) == len(STEPS)
    return raw, stamps


def verify(prior, out):
    initial = starts(prior)
    data = inputs(prior, out)
    cases, events, versions = {}, {}, set()
    for trial in range(TRIALS):
        key = f'{trial:02}-Plain'
        for kind in KINDS:
            name = f'{trial:02}-{kind}'
            rows = data[name]
            raw, stamps = inspect(out/name, trial, rows, initial, versions)
            changed = (rows != data[key]).any(axis=1)
            if kind == 'Plain':
                reference, common = raw, stamps
            else:
                stop = int(np.flatnonzero(changed)[0])
                identical(reference[:stop], raw[:stop], name+' common forecasts')
                for n in STEPS:
                    assert (common[str(n)] == stamps[str(n)]) == (n <= stop), (name,n)
            cases[name], events[name] = scan(raw, changed)
            print(name, cases[name], 'verified', flush=True)
    assert len(versions) == 1
    tests = {rule:totals(cases, rule) for rule in ('twice','rolling')}
    report = dict(cases=cases, tests=tests)
    assert read(out/'summary.json') == report, tests
    assert read(out/'events.json') == events, 'event IDs and losses'
    payload = json.dumps(dict(result=report,events=events), allow_nan=False)
    assert (out/'comparison.html').read_text().count('const src='+payload) == 1
    print('Verified 24 trajectories, 96 clocks, common forecasts, both alarms and viewer.', tests)


def compare(left, right):
    assert left.resolve() != right.resolve()
    for file in ('addresses.npy','data.json','events.json','summary.json','comparison.html'):
        assert (left/file).read_bytes() == (right/file).read_bytes(), file
    for trial in range(TRIALS):
        for kind in KINDS:
            name = f'{trial:02}-{kind}'
            a,b = left/name, right/name
            identical(np.load(left/(name+'.npy')), np.load(right/(name+'.npy')), name)
            identical(np.load(a/'loss.npy'), np.load(b/'loss.npy'), name)
            assert (a/'state.json').read_bytes() == (b/'state.json').read_bytes(), name
            stamps = read(a/'state.json')['stamps']
            for n in STEPS:
                file = f'{n:05}.pt'
                assert fingerprint(load(a/file)) == fingerprint(load(b/file)) == stamps[str(n)], (name,n)
    print('Exact repeat of materials, 24 loss arrays, 96 logical checkpoints, events, scores and viewer.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', type=Path, nargs=2)
    args = parser.parse_args()
    (compare if args.compare else verify)(*args.paths)
