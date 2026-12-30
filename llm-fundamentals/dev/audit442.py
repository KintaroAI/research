"""F442 CPU self-review. Independently recover starts, active sources and all decisions."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest, load
from audit359 import solve

ARMS = ('Bookends', 'Rotate', 'First', 'Latest')
ORDER = ('Short', 'Long')
N = 96000
equal = np.testing.assert_array_equal


def fingerprint(value):
    return sha256(np.ascontiguousarray(value)).hexdigest()


def epochs(ids, words):
    """Recover F396 and F411 batches with raw byte-pair checks over each candidate."""
    internal = np.array([b'\n\n' in word for word in words])
    left = np.array([word[:1] == b'\n' for word in words])
    right = np.array([word[-1:] == b'\n' for word in words])
    spans = {}
    avoid = set()
    for key, seed in ((396, 3731), (411, 4031)):
        keep = {}
        rng = np.random.default_rng(seed)
        while len(keep) < 196608:
            candidates = rng.integers(0, len(ids)-127, 32768)
            row = ids[candidates[:, None]+np.arange(128)]
            broken = internal[row].any(1)
            broken |= (right[row[:, :-1]] & left[row[:, 1:]]).any(1)
            for start in candidates[~broken]:
                if start not in avoid:
                    keep[int(start)] = True
        spans[key] = np.array(list(keep)[:196608])
        avoid.update(spans[key])
    return spans, internal, left, right


def streams(root, stream, cfg):
    p = root/'exp_00257/001_corpus'
    ids = np.memmap(p/'train.bin', mode='r', dtype='<u2')
    assert digest(p/'train.bin') == load(p/'verified.json')['splits']['train']['sha']
    words = [bytes.fromhex(t) for t in load(p/'pieces.json')]
    prior, internal, left, right = epochs(ids, words)
    prior.update({k: np.random.default_rng(seed).integers(len(ids)+1-width, size=n)
                  for k, width, n, seed in ((259, 8, 2560000, 2591), (314, 64, 960000, 2631),
                                             (354, 64, 262144, 3272))})
    width = {259: 8, 314: 64, 354: 64, 396: 128, 411: 128}
    assert {str(k): fingerprint(x) for k, x in prior.items()} == cfg['earlier']
    touched = np.empty(len(ids), bool)
    for offset in range(0, len(ids), 1000000):
        a = ids[offset:offset+1000001]
        touched[offset:offset+len(a)] = internal[a]
        paired = right[a[:-1]] & left[a[1:]]
        touched[offset:offset+len(a)-1] |= paired
        touched[offset+1:offset+len(a)] |= paired
        # Retain the pair crossing the previous chunk.
        if offset:
            touched[offset] |= right[ids[offset-1]] & left[a[0]]
    gaps = np.flatnonzero(touched)
    del touched
    rows = stream['starts']
    assert rows.shape == (3, N) and (np.diff(np.sort(rows.ravel())) >= 128).all()
    # Count forbidden start positions, including intervals touching a delimiter.
    forbid = np.zeros(len(ids)+1, dtype='i2')
    def forbid_ranges(index, w):
        np.add.at(forbid, np.maximum(index-127, 0), 1)
        np.add.at(forbid, index+w, -1)
    forbid_ranges(gaps, 1)
    for key in (354, 396, 411):
        forbid_ranges(prior[key], width[key])
    np.cumsum(forbid, dtype='i2', out=forbid)
    assert not forbid[rows].any() and forbid.min() >= 0
    gen = np.random.default_rng(4421)
    count = 0
    expected = rows.ravel()
    while count < len(expected):
        for j in gen.integers(len(ids)-127, size=32768):
            if forbid[j]:
                continue
            assert expected[count] == j
            forbid[max(0, j-127):j+128] = 1
            count += 1
            if count == len(expected):
                break
    del forbid
    for stage, starts in enumerate(rows):
        left_end = np.searchsorted(gaps, starts)
        story_start = np.r_[-1, gaps][left_end]+1
        story_end = np.r_[gaps, len(ids)][left_end]-1
        assert (story_start <= starts).all() and (story_end >= starts+127).all()
        checks = {'F'+str(k): (x, width[k]) for k, x in prior.items()}
        checks.update({'G'+str(k+3): (rows[k], 128) for k in range(stage)})
        assert set(checks) == set(cfg['overlap'][stage])
        for label, (old, size) in checks.items():
            index = np.sort(old)
            def events(lower, upper):
                slot = np.searchsorted(index, upper, side='right')-1
                return int(((slot >= 0) & (index[slot]+size > lower)).sum())
            item = dict(shared=events(starts, starts+127), story=events(story_start, story_end),
                        same=int(np.isin(starts, index).sum()))
            assert cfg['overlap'][stage][label] == item
            if label not in ('F259', 'F314'):
                assert item['shared'] == 0
    rng = np.random.default_rng(4422)
    m = 2*rows.size
    for j in range(0, m, 32000):
        slot = np.argsort(rng.random((32000, 64), dtype='f4'), axis=1)[:, :8]
        equal(slot, stream['slots'][j:j+32000])
    equal(rng.integers(10000, size=(m, 8), dtype='u2'), stream['labels'])
    clean = ids[expected[:, None]+np.arange(128)].reshape(m, 64)
    replaced = clean.copy()
    replaced[np.arange(m)[:, None], stream['slots']] = stream['labels']
    assert cfg['replacements'] == (replaced != clean).sum()
    assert fingerprint(np.hstack([clean, replaced])) == cfg['schedule']
    for field, value in cfg['stream'].items():
        assert fingerprint(stream[field]) == value
    t = np.arange(1, 6001)
    curve = .1+.9*.5*(1.+np.cos(np.pi*(t-256)/5744))
    curve[:256] = t[:256]/256
    np.testing.assert_allclose(stream['rate'], curve*.00005, rtol=1e-6, atol=0)


def assignments(arm, generation):
    if arm == 'Rotate':
        draw = np.random.default_rng(44230+generation)
        pairs = list(combinations(range(generation), 2))
        rows = []
        for c in range(60//len(pairs)):
            for rank in draw.permutation(len(pairs)):
                x, y = pairs[rank]
                rows.append((y, x) if c % 2 else (x, y))
        for col in np.array(rows).T:
            equal(np.bincount(col), np.full(generation, 60//generation))
        return np.array(rows)
    last = generation-1
    a, b = {'Bookends': (0, last), 'Latest': (last, last), 'First': (0, 0)}[arm]
    return np.tile([a, b], (60, 1))


def identity(path, record):
    assert digest(path) == record['sha'] and path.stat().st_size == record['bytes']


def state(path, label=None):
    d = torch.load(path, weights_only=True, map_location='cpu')
    h = sha256()
    length = 0
    for name, tensor in d.items():
        if label is None or name.startswith(label):
            x = tensor.detach().numpy().tobytes()
            length += len(x)
            h.update(x)
    return h.hexdigest(), length


def losses(path, log):
    identity(path, log['losses'])
    a = np.load(path, allow_pickle=False)
    assert a.shape == (log['steps'], 17) and np.isfinite(a).all()
    x = a.T.astype('f8')
    assert (x[16] > 0).all() and (x[1] > 0).all()
    rec = np.mean(x[11:15], axis=0)+.5*x[15]
    levels = [x[j]*.1+x[j+1]+x[j+2] for j in (5, 8)]
    for j, row in enumerate((rec, *levels)):
        np.testing.assert_allclose(x[j+2], row, atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(x[0], rec+.5*(levels[0]+levels[1])+.25*x[16], atol=1e-5, rtol=1e-6)
    val = log['validation']
    failed = max(val[k]['token'] for k in ('2048', '4096')) < .90
    assert log['steps'] == (4096 if failed else 6000)
    assert set(val) == {'0', '512', '2048', '4096'} | (set() if failed else {'6000'})


def active_writers(out, root, cfg, result, traces):
    s = result['snapshots']
    paths = ['exp_00354/001_relative/Split.pt', 'exp_00396/001_stableforecast/Practice.pt',
             'exp_00411/001_pairpractice/Pair.pt']
    for i, p in enumerate(paths):
        assert digest(root/p) == cfg['weights'][str(i)]
        name = 'G'+str(i)
        fn = out/(name+'.tree.pt')
        identity(fn, s[name])
        assert state(root/p, 'tree.') == state(fn) == (s[name]['state'], s[name]['tensor'])
    initial, n = state(root/paths[2])
    assert cfg['parameters']['live']*4 == n and initial == cfg['initial']
    assert cfg['parameters']['tree']*4 == s['G2']['tensor']
    for arm in ARMS:
        prev = initial
        for stage in (3, 4, 5):
            label = arm+'G'+str(stage)
            expected = assignments(arm, stage)
            equal(traces[label], expected)
            if label not in result['training']:
                earlier = result['training'][arm+'G3']
                assert earlier['steps'] == 4096 or result['training'][arm+'G4']['steps'] == 4096
                continue
            row = result['training'][label]
            assert prev == row['initial']
            checkpoint = out/(label+'.pt')
            identity(checkpoint, row['model'])
            prev = state(checkpoint)[0]
            assert prev == row['state']
            fn = out/(label+'.tree.pt')
            identity(fn, s[label])
            assert state(checkpoint, 'tree.') == state(fn) == (s[label]['state'], s[label]['tensor'])
            losses(out/(label+'.npy'), row)
            source = [s[('' if j < 3 else arm)+'G'+str(j)] for j in range(stage)]
            used = np.unique(expected).tolist()
            assert row['storage'] == dict(writers=used, disk=sum(source[i]['bytes'] for i in used),
                                          tensor=sum(source[i]['tensor'] for i in used),
                                          active_tensor=2*source[0]['tensor'])
            assert row['sources'] == [[source[a]['state'], source[b]['state']]
                                      for a, b in expected[:(row['steps']+99)//100]]


def intervals(expected, data):
    assert set(expected) == set(data)
    for n, seed in ((2048, 4423), (8192, 4424)):
        names = [k for k, v in data.items() if len(v) == n]
        series = np.stack([data[k] for k in names], axis=1).astype('i1')
        means = series.mean(0)
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(200):
            row = rng.integers(n, size=(25, n), dtype='i4')
            draws.append(series[row].mean(1))
        bounds = np.quantile(np.vstack(draws), [.025, .975], axis=0)
        for j, name in enumerate(names):
            assert expected[name]['mean'] == means[j]
            np.testing.assert_allclose(bounds[:, j], expected[name]['bounds'], rtol=0, atol=1e-13)


def recount(a, row, text, perm):
    hit = {}
    for i, ids in enumerate(a['decoded']):
        k = 'G'+str(i)
        mask = ids == text
        hit[k] = mask.sum(1) == 64
        assert int(mask.sum()) == row[k]['tokens']
    for label in ORDER:
        assert a[label].shape == (8192, 4, 4) and np.isfinite(a[label]).all()
        _, hit[label] = solve(a[label], perm)
    assert set(row) == set(hit)
    for k, v in hit.items():
        assert int(v.sum()) == row[k]['exact']
    return hit


def comparison(r, arrays, text, perm):
    ci = r['intervals']
    start = recount(arrays['Start'], r['start'], text, perm)
    final, effects = {}, {}
    for arm in ARMS:
        baseline = start.copy()
        failure, uncertain = None, False
        for g in range(3, 6):
            stage = arm+'G'+str(g)
            if stage not in r['training']:
                assert failure is not None
                break
            s = r['stages'][stage]
            a = arrays[stage]
            assert a['wire'].shape == (2048, 1024) and a['wire'].dtype == np.uint8
            assert a['decoded'].shape == (g+1, 2048, 64)
            hit = recount(a, s['metrics'], text, perm)
            points = (r['training'][stage]['steps'] == 6000 and
                      hit['Short'].mean() >= .45 and hit['Long'].mean() >= .40)
            exact = [int(hit['G'+str(j)].sum()) for j in range(g+1)]
            assert s['minimum'] == min(exact) and s['worst'] == 'G'+str(np.argmin(exact))
            points &= min(exact) >= 1741
            passed = True
            for k, earlier in baseline.items():
                row = s['metrics'][k]
                d = hit[k].astype(int)-earlier
                assert row['lost'] == int((d < 0).sum()) and row['repaired'] == int((d > 0).sum())
                effects[stage+'-'+k] = d
                points &= d.mean() >= -.05
                passed &= ci[stage+'-'+k]['bounds'][0] > -.05
            status = 'success' if passed else 'inconclusive'
            if not points:
                status = 'negative'
                if failure is None:
                    failure = g
            uncertain |= not passed
            assert s['status'] == status
            baseline['G'+str(g)] = hit['G'+str(g)]
            if g == 5 and r['training'][stage]['steps'] == 6000:
                final[arm] = hit
        result = 'negative' if failure is not None else ('inconclusive' if uncertain else 'success')
        assert r['paths'][arm] == dict(status=result, first_failure=failure)
    for other in ('Rotate', 'First', 'Latest'):
        if 'Bookends' in final and other in final:
            for k, right in final['Bookends'].items():
                effects['vs'+other+'-'+k] = right.astype(int)-final[other][k]
    intervals(ci, effects)
    decision = r['paths']['Bookends']['status']
    if 'Rotate' not in final:
        decision = 'unresolved'
    elif decision != 'negative':
        for name in ('vsRotate-G1', 'vsRotate-G2'):
            if effects[name].mean() < -.02:
                decision = 'negative'
                break
            if ci[name]['bounds'][0] < -.02:
                decision = 'inconclusive'
    assert r['decision'] == decision
    return start


def sources(root, cfg):
    for key, sha in cfg['sources'].items():
        directory = next((root/('exp_'+key.zfill(5))).glob('001_*'))
        assert digest(directory/'verified.json') == sha
        assert digest(directory/'setup.json') == load(directory/'verified.json')['setup']
    assert cfg['sources']['411'] == '0400babbae207f79c61962cbd438fbe2cc3ee12f9afad6498164200e7b9f5f0f'
    parent = root/'exp_00411/001_pairpractice'
    assert load(parent/'verified.json')['raw']['Pair'] == digest(parent/'Pair.npz')
    a = dict(np.load(parent/'Pair.npz'))
    for k, sha in cfg['history'].items():
        assert fingerprint(a[k]) == sha
    for path, key in [('exp_00354/001_relative/Split.npz', 'oldwire'),
                      ('exp_00396/001_stableforecast/Practice.npz', 'middlewire')]:
        with np.load(root/path) as z:
            equal(z['ids'], a['ids'])
            equal(z['wire'], a[key])
    return a


def main(out, root):
    cfg = load(out/'setup.json')
    r = load(out/'verified.json')
    assert r == load(out/'scores.json') and r['setup'] == digest(out/'setup.json')
    for mod, value in cfg['code'].items():
        assert digest(Path(__file__).with_name(mod+'.py')) == value
    spec = Path(__file__).resolve().parents[1]/'tasks/00430-subword-lifespan.json'
    assert cfg['spec_sha256'] == digest(spec) and digest(spec.with_suffix('.md')) == load(spec)['plan_sha256']
    parent = sources(root, cfg)
    with np.load(root/'exp_00359/001_ordering/Contiguous.npz') as z:
        perm = z['perm']
    assert fingerprint(perm) == cfg['inputs']['perm']
    arrays = {}
    for name, value in r['raw'].items():
        f = out/(name+'.npz')
        assert digest(f) == value
        with np.load(f) as z:
            arrays[name] = dict(z)
    print('Rebuilding the 288,000 stream windows', flush=True)
    streams(root, arrays['Stream'], cfg)
    active_writers(out, root, cfg, r, arrays['Stream'])
    first = comparison(r, arrays, parent['ids'], perm)
    for k, v in first.items():
        if k in ORDER:
            prev = solve(parent[k+'Contiguous'], perm)[1]
            broken = solve(np.roll(arrays['Start'][k], 1, axis=0), perm)[1]
            assert broken.mean() < .10 and v.mean() >= (.45 if k == 'Short' else .40)
        else:
            ix = int(k[-1])
            prev = np.all(parent[('old', 'middle', 'new')[ix]] == parent['ids'], axis=1)
            damaged = np.roll(arrays['Start']['decoded'][ix], 1024, axis=0)
            broken = np.all(damaged == parent['ids'], axis=1)
            assert broken.mean() < .05 and v.mean() >= .85
        assert (prev == v).mean() >= .98 and abs(prev.mean()-v.mean()) <= .01
        assert cfg['reference'][k] == dict(previous=int(prev.sum()), exact=int(v.sum()),
                                            same=int((v == prev).sum()), damaged=int(broken.sum()), count=len(v))
    print('Checked starts and overlaps, writer assignments, weights, logs,',
          len(r['training']), 'stages,', len(r['intervals']), 'intervals and all decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
