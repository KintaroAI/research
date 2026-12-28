"""F118 read-only audit. No detector, score or rendering code is imported."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

import verify_protect as prior

STAMPS = {'SG': '4c2a7ae9492da1e8571f04c568eeef32d480a1a2d99e899369e5f73afd1c08c5',
          'GS': 'f4839c47d8b03027e9d86e4c9ac2ec37bd709810f9d5c756364941a1adcded89'}
ONSET = sorted([x+j for x in range(276, 16384, 2048) for j in (0, 32)])
KNOWN = {'SG': (302, 335), 'GS': (303, 332)}
LABELS = ['Winner', 'Loss', 'Either']
N = 32768
WIDTH = 32
BITS = 1 / np.log(2)


def same(got, expected, where='summary'):
    """Check all fields. Allow roundoff from different summation orders."""
    assert type(got) is type(expected), (where, type(got), type(expected))
    if isinstance(expected, dict):
        assert got.keys() == expected.keys(), (where, got.keys() ^ expected.keys())
        for k in got:
            same(got[k], expected[k], where+'.'+k)
    elif isinstance(expected, list):
        for a, b in zip(got, expected, strict=True):
            same(a, b, where)
    elif isinstance(expected, float):
        assert np.isfinite(got) and abs(got-expected) < 1e-9, (where, got, expected)
    else:
        assert got == expected, (where, got, expected)


def select(prefix, mask):
    # Search the invited pair(s) in reverse, so <= replaces ties.
    ids = np.full(len(prefix), -1)
    value = np.full(len(prefix), np.inf)
    for i in (3, 2, 1, 0):
        take = mask[:, i] & (prefix[:, i] <= value)
        ids[take] = i
        value[take] = prefix[take, i]
    assert ids.min() >= 0
    return ids, value*BITS/WIDTH


def alarms(ids, values):
    """Direct readings of disjoint windows before and including each observation."""
    view = np.lib.stride_tricks.sliding_window_view
    block = view(ids[1:], 288)
    possible = np.zeros(len(block), dtype=np.int64)
    for child in range(4):
        wins = block == child
        old = wins[:, :256].sum(axis=1)
        candidate = wins[:, 256:].sum(axis=1)
        np.maximum(possible, candidate, out=possible, where=old <= 63)
    losses = view(values[1:], 288)
    a = losses[:, :256]
    b = losses[:, 256:]
    # 5*sqrt(1/32+1/256) is 15/16.
    margin = b.mean(axis=1) - a.mean(axis=1) - (15/16)*a.std(axis=1, ddof=1)
    identity = possible > 23
    higher = margin > 0
    return np.asarray([identity, higher, np.logical_or(identity, higher)]), possible, margin


def episode(hits, start):
    # Convert every observation number to a phase, including on either boundary.
    times = np.where(hits)[0]+1
    steps = times[np.diff(times, prepend=-100) > 1]
    end = len(hits)
    if start:
        edges = [start, start+64, start+16384]
        status = ['early', 'timely', 'late', 'return', 'miss']
    else:
        edges = [end, end, end]
        status = ['false', '', '', '', 'quiet']

    def counts(a):
        return np.bincount(np.searchsorted(edges, a), minlength=4).tolist()

    windows = counts(times)
    first = next((k for k, value in enumerate(windows) if value), 4)
    return dict(alarm=int(times[0]) if len(times) else None, status=status[first],
                passed=(first == (1 if start else 4)), windows=windows, runs=counts(steps))


def audit_case(prefix, mask, difference, offset, packed):
    ids, costs = select(prefix, mask)
    flags, top, margin = alarms(ids, costs)
    assert packed.shape == (3, 4096) and packed.dtype == np.uint8
    np.testing.assert_array_equal(flags, np.unpackbits(packed, axis=1))
    rules = {k: episode(f, offset) for k, f in zip(LABELS, flags, strict=True)}
    focus = None
    if offset:
        i = len(costs)-N+offset
        lo, hi = slice(i-256, i), slice(i, i+64)
        focus = dict(prior=[int(np.sum(ids[lo] == j)) for j in range(4)],
                     changed=[int(np.sum(ids[hi] == j)) for j in range(4)],
                     prior_bpc=float(sum(costs[lo])/256), changed_bpc=float(sum(costs[hi])/64),
                     eligible=top[offset:offset+64].tolist(), excess=margin[offset:offset+64].tolist())
    before = int(np.count_nonzero(mask[:-N]))
    calls = int(np.count_nonzero(mask))-before
    erased = np.count_nonzero(np.argmin(prefix[-N:], axis=1) != ids[-N:])
    return dict(rules=rules, edits=difference, history=before, prefixes=calls, targets=calls*32,
                excluded=int(erased), focus=focus)


def control(up, order, name, rows, mask, prefix, expected):
    path = up/order/name
    metadata = prior.read(path/'state.json')
    assert metadata['order'] == order and metadata['case'] == name and metadata['seed'] == 2701
    assert metadata['data']['stream'] == prior.digest(rows)
    with np.load(path/'train.npz') as z:
        prior.identical(z['mask'], mask, path)
        losses = prior.losses(z['originals'], (33056, 128, 4))
    ref = losses[:, :32].astype(float).sum(axis=1)
    old = prior.originals(losses, mask)[0]
    new = select(prefix, mask)[0]
    assert prior.alarm(old) == prior.alarm(new) == metadata['alarm'] == expected
    max_bpc = float(np.max(np.abs(ref-prefix))*BITS/32)
    assert max_bpc < .0001
    return dict(error=max_bpc, alarm=expected, different=int(np.sum(old != new)),
                reference=prior.digest(ref))


def check_precision(losses, mask, exact, single, double):
    """Keep the strict double check on every score entering either alarm."""
    prior.identical(losses, exact, 'single precision replay')
    fp32 = np.abs(single-losses)*BITS/32
    fp64 = np.abs(double-losses)*BITS/32
    assert fp32.max() < .00001 and fp64.max() < .0001
    for use in (mask, np.ones_like(mask)):
        winner, _ = select(losses, use)
        np.testing.assert_array_equal(winner, select(double, use)[0])
        assert fp64[np.arange(len(winner)), winner].max() < .00001
    return fp32, fp64


@torch.inference_mode()
def audit_scores(models, rows, losses, mask, label):
    """Replay sampled prefixes and check full causal 128-position forecasts."""
    indices = {0, 287, 288, len(rows)-1}
    for k in ONSET:
        for boundary in (k, k+16384):
            indices.update(288+boundary+d for d in (-1, 0, 31, 63))
    indices.update(np.random.default_rng(118).choice(len(rows), 128, replace=False).tolist())
    sample = sorted(indices)
    x = torch.tensor(rows[sample], dtype=torch.long)

    def replay(width, dtype):
        result = []
        for net in models:
            net.to(dtype=dtype)
            total = []
            for batch in x.split(128 if width == 32 else 32):
                logits = net(batch[:, :width])[0][:, :32]
                truth = batch[:, 1:33, None]
                if width == 32:
                    cost = -torch.log_softmax(logits, -1).gather(2, truth).squeeze(2)
                else:
                    cost = torch.logsumexp(logits, 2) - torch.take_along_dim(logits, truth, 2).squeeze(2)
                total.append(cost.sum(1, dtype=torch.float64).numpy())
            result.append(np.concatenate(total))
        return np.stack(result, axis=1)

    exact = replay(32, torch.float32)
    single = replay(128, torch.float32)
    double = replay(128, torch.float64)
    fp32, fp64 = check_precision(losses[sample], mask[sample], exact, single, double)
    print(label, exact.size, 'exact prefix checks, full single/double max bpc difference',
          float(fp32.max()), float(fp64.max()))
    for i, j in zip(*np.where(fp64 >= .00001)):
        print('Double precision warning on losing original', label, 'row', sample[i],
              'child', j, 'invited', bool(mask[sample[i], j]), 'bpc', float(fp64[i, j]))
    updated = losses.copy()
    updated[sample] = double
    return updated


def check_alarms(prefix, adjusted, mask, packed):
    """Substitute every sampled double precision sum before recomputing alarms."""
    ids, _ = select(prefix, mask)
    changed, values = select(adjusted, mask)
    np.testing.assert_array_equal(changed, ids)
    flags = alarms(changed, values)[0]
    np.testing.assert_array_equal(flags, np.unpackbits(packed, axis=1))


def origins(base, order, expected):
    directory = base/order/'00000'
    children = prior.load(directory/'Table.pt')
    stamps = prior.fingerprint(children)
    assert sha256(json.dumps(stamps, sort_keys=True).encode()).hexdigest() == STAMPS[order]
    assert prior.read(directory/'state.json')['arms']['Table']['fingerprints'] == stamps
    assert stamps['models'] == expected
    models = []
    for child in children:
        net = prior.Model(200, 0)
        net.load_state_dict(child['model'])
        models.append(net.double().eval())
    return models


def check_hits(all_rows, old):
    """Recover the complete list of overlaps before paired exclusions."""
    index = {}
    for label, probes in [('old', old)] + [(name, x[-512:]) for name, x in all_rows.items()]:
        for i, row in enumerate(probes):
            blob = row.tobytes()
            for j in range(82):
                index.setdefault(blob[j:j+48], []).append((label, i))
    hits = []
    for label, excerpts in all_rows.items():
        for i, row in enumerate(excerpts[:65536]):
            blob = row.tobytes()
            for j in range(82):
                for candidate, test in index.get(blob[j:j+48], []):
                    assert label == candidate == 'Reverse', (label, candidate)
                    hits.append((i, test))
    assert len(hits) == 11
    assert set(hits) == {(10070, 61), (11899, 164), (14621, 238), (28338, 344),
                         (33374, 344), (46381, 214), (53904, 374)}
    print('11 windows in 6 excluded H probes, zero overlaps in remaining 506 per spelling')


def passages(base, hashes):
    metadata = (base/'data.json').read_bytes()
    assert sha256(metadata).hexdigest() == prior.METADATA
    info = json.loads(metadata)
    with np.load(base/'data.npz') as z:
        assert {k: prior.digest(z[k]) for k in z.files} == info['hashes']
        plain = np.concatenate((z['train'], z['test'][-512:]))
        old, locations = z['test'][:2560], z['offsets']
    assert len(plain) == len(locations) == 66048
    other = np.empty_like(plain)
    for key in ('4', '5'):
        path = Path(__file__).resolve().parent/f'data/tinystories/TinyStories_all_data/data0{key}.json'
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == info['sources'][key]
        records = json.loads(raw)
        del raw
        for j, (shard, i, pos) in enumerate(locations):
            if shard == int(key):
                record = records[i]
                assert record['source'] == 'GPT-3.5'
                text = re.sub('[^a-z]+', ' ', record['story'].lower()).strip()
                token = re.sub('[a-z]+', lambda match: match[0][::-1], text)
                assert text[pos:pos+129].encode() == plain[j].tobytes()
                other[j] = list(token[pos:pos+129].encode())
        del records

    def translate(pair):
        mapping = bytes.maketrans(pair, pair[::-1])
        return np.frombuffer(plain.tobytes().translate(mapping), dtype=np.uint8).reshape(plain.shape)

    rows = dict(Plain=plain, io=translate(b'io'), rs=translate(b'rs'), Reverse=other)
    assert {k: prior.digest(x) for k, x in rows.items()} == hashes
    check_hits(rows, old)
    return {k: x[32480:65536] for k, x in rows.items()}


def compare(left, right):
    for directory in (left, right):
        assert {p.name for p in directory.iterdir()} == {
            'SG.npz', 'GS.npz', 'crossings.npz', 'summary.json', 'comparison.html'}
    for name in ('SG', 'GS', 'crossings'):
        with np.load(left/(name+'.npz')) as a, np.load(right/(name+'.npz')) as b:
            assert set(a.files) == set(b.files)
            for k in a.files:
                prior.identical(a[k], b[k], name+'/'+k)
            print(name, len(a.files), 'arrays byte-identical including shape and dtype')
    for name in ('summary.json', 'comparison.html'):
        assert (left/name).read_bytes() == (right/name).read_bytes(), name
        print(name, 'byte-identical')


def verify(fixed, base, up, out):
    torch.set_num_threads(6)
    record = prior.read(out/'summary.json')
    assert set(record) == {'source', 'torch', 'threads', 'rendered', 'frozen', 'controls', 'cases', 'passed'}
    assert re.fullmatch('[a-f0-9]{40}', record['source'])
    assert record['torch'] == str(torch.__version__) and record['threads'] == 6
    assert set(record['frozen']) == set(record['controls']) == set(STAMPS)
    rows = passages(base, record['rendered'])
    audited = {}
    with np.load(out/'crossings.npz') as archive:
        for order in STAMPS:
            models = origins(base, order, record['frozen'][order])
            table = prior.selector(fixed, order)
            masks, scores, adjusted = {}, {}, {}
            with np.load(out/(order+'.npz')) as z:
                assert set(z.files) == {k+'_'+f for k in rows for f in ('prefix', 'mask')}
                for name, x in rows.items():
                    mask = masks[name] = prior.invitations(x, table)
                    prior.identical(mask, z[name+'_mask'], name)
                    score = scores[name] = z[name+'_prefix']
                    assert score.dtype == np.float64 and score.shape == (33056, 4)
                    assert (score > 0).all() and np.isfinite(score).all()
                    adjusted[name] = audit_scores(models, x, score, mask, order+'/'+name)
            references = {}
            for style, text in rows.items():
                for offset in ([0] if style == 'Plain' else ONSET):
                    lo, hi = offset+288, offset+288+16384

                    def splice(values):
                        return np.concatenate((values['Plain'][:lo], values[style][lo:hi],
                                               values['Plain'][hi:]))

                    stream, prefix, mask, doubles = map(splice, (rows, scores, masks, adjusted))
                    counts = np.count_nonzero(stream != rows['Plain'], axis=0)
                    edits = list(map(int, (counts[0], counts[1:33].sum(), counts[1:].sum())))
                    for mode in ('Free', 'Table'):
                        use = mask if mode == 'Table' else np.full((33056, 4), True)
                        key = f'{order}-{style}-{offset}-{mode}'
                        expected = audit_case(prefix, use, edits, offset, archive[key])
                        check_alarms(prefix, doubles, use, archive[key])
                        same(record['cases'][key], expected, key)
                        audited[key] = expected['rules']
                    if not offset or (style == 'io' and offset in [276, 308]):
                        label = {0: 'Plain', 276: 'Early', 308: 'Late'}[offset]
                        t = KNOWN[order][ONSET.index(offset)] if offset else None
                        references[label] = control(up, order, label, stream, mask, prefix, t)
            same(record['controls'][order], references)
            print(order, 'verified all streams, F113 controls and prefix charges')
        assert len(archive.files) == len(audited) == 196
        assert set(archive.files) == set(audited) == set(record['cases'])
    gates = {}
    for mode in ('Free', 'Table'):
        subset = [v for k, v in audited.items() if k.split('-')[-1] == mode]
        gates[mode] = {label: not any(not case[label]['passed'] for case in subset)
                       for label in LABELS}
    same(record['passed'], gates)
    print('All', 196*32768*3, 'crossing decisions verified before and after sampled double substitutions', gates)


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        compare(*map(Path, sys.argv[2:]))
    else:
        verify(*map(Path, sys.argv[1:]))
