"""F301. CPU-only audit from stored packet bytes, reader hashes, costs and answer scores."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00289-subword-retrieve.json'
N, M = 2048, 512
TOTAL = N + 2*M
KEYS = ('Both', 'Mean', 'Next', 'Synopsis')
SELECT = (*KEYS, 'Trigram', 'Fixed', 'Recent', 'Random')
equal = np.testing.assert_array_equal


def check(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (actual.keys() ^ expected.keys())
        for name, value in expected.items():
            try:
                check(actual[name], value)
            except Exception as e:
                raise AssertionError(name) from e
    elif isinstance(expected, (str, bool, int)):
        assert actual == expected, (actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def provenance(out, paths):
    cfg, result = load(out/'setup.json'), load(out/'verified.json')
    assert result == load(out/'scores.json') and digest(out/'setup.json') == result['setup']
    assert digest(SPEC) == cfg['spec_sha256']
    task = load(SPEC)
    assert digest(SPEC.with_suffix('.md')) == task['plan_sha256']
    for k, v in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == v
    for gate, obs in zip(task['input']+task['control']+task['measurement'], cfg['observations'], strict=True):
        assert gate['group'] == obs['group'] and gate['metric'] == obs['metric'] == 'errors'
        assert obs['value'] == gate['limit'] == 0 and gate['op'] == '==' and obs['count'] >= gate['min_count']
    for p, i in zip(paths, (257, 258, 263, 284, 289, 293), strict=True):
        r = load(p/'verified.json')
        assert digest(p/'verified.json') == cfg[f'f{i}'] and r == load(p/'scores.json')
        assert digest(p/'setup.json') == (r['training']['setup'] if i == 258 else r['setup'])
        if i == 257:
            assert digest(p/'report.bin') == r['splits']['report']['sha']
            assert digest(p/'pieces.json') == load(p/'setup.json')['artifacts']['pieces.json']
        elif i == 258:
            assert digest(p/'rows.json') == r['rows'] and digest(p/'terminal.pt') == r['training']['weights']
        elif i == 263:
            assert digest(p/'Mean.pt') == r['updates']['Mean']['weights']
        elif i in (284, 289):
            for k in (['Next', 'Synopsis'] if i == 284 else ['Both']):
                assert digest(p/(k+'.pt')) == r['training'][k]['weights']
                assert digest(p/(k+'-val.npz')) == r['raw'][k+'-val']
            if i == 289:
                assert digest(p/'Both-report.npz') == r['raw']['Both-report']
        else:
            assert cfg['frozen'] == load(p/'setup.json')['frozen']
            for k in ('examples', 'Mean', 'Synopsis', 'results-Full', 'results-Tail'):
                assert digest(p/(k+'.npz')) == r['raw'][k]
    for k, v in result['raw'].items():
        assert digest(out/(k+'.npz')) == v
    return result


def cases(f257, f258, f293):
    pieces = [bytes.fromhex(z) for z in load(f257/'pieces.json')]
    with np.load(f293/'examples.npz') as f:
        text, labels, c, offset = (f[k] for k in ('text', 'labels', 'context', 'cues'))
    stream = np.fromfile(f257/'report.bin', dtype='<u2')
    equal(text, [stream[j*960:j*960+576] for j in range(N)])
    equal((c[:, 0] != c[:, 1]).sum(1), np.ones(M))
    equal((c[:, 0] != c[:, 1]).argmax(1), offset)
    equal(np.bincount(offset//64, minlength=8), [0, 1, 4, 30, 107, 230, 36, 104])
    for i, row in enumerate(load(f258/'rows.json')):
        assert row['group'] == ('medium' if i < 128 else 'far' if i < 256 else 'transfer')
        assert offset[i] == row['cue'][0][0]-row['lo'][0][0]+544 == 543-row['token_gap']
        for ids in [*labels[i], c[i, :, offset[i]]]:
            assert [pieces[x].decode().lstrip(' ') for x in ids] == row['pair']
    h = np.vstack([text[:, :-32], c.reshape(-1, 544)])
    return h[:, :512].reshape(TOTAL, 8, 64), h[:, 512:], text[:, 544:], offset, pieces


def geometry(data):
    """Compute cosine a second way with explicit matrix products per row."""
    def centered(prefix):
        w, v = data[prefix+'wire'], data[prefix+'val']
        assert w.shape == (TOTAL*(8 if prefix == 'p' else 1), 1024)
        assert v.shape == (256 if prefix == 'p' else 1024, 1024)
        assert w.dtype == v.dtype == np.uint8
        x = w.view('<f2').astype('f8')
        assert np.isfinite(x).all()
        assert np.max(abs(np.square(x.reshape(-1, 256)).sum(1)-1)) < .002
        x -= v.view('<f2').mean(0, dtype='f8')
        x /= np.linalg.norm(x, axis=1)[:, None]
        return x
    q, p = centered('q'), centered('p')
    return (p.reshape(TOTAL, 8, 512) @ q[:, :, None])[:, :, 0]


def rankings(out, f284, f289, f293, src, tail, cues, pieces, read):
    with np.load(out/'similarities.npz') as f:
        sims = dict(f)
    for key in KEYS:
        with np.load(out/f'key-{key}.npz') as f:
            data = dict(f)
        if key != 'Mean':
            with np.load((f289 if key == 'Both' else f284)/f'{key}-val.npz') as f:
                for z in ('q', 'p'):
                    equal(data[z+'val'], f[z+'wire'])
        if key in ('Mean', 'Synopsis'):
            with np.load(f293/f'{key}.npz') as f:
                equal(data['pwire'][:N*8], f['text'])
                equal(data['pwire'][N*8:], f['names'])
        if key == 'Both':
            # F289 and F293 sample F257 report at different strides.
            # Recheck live writes and root-only reads on their intersection.
            starts = np.arange(N)[:, None]*960+np.arange(8)*64
            mask = (starts % 768 == 0) & (starts//768 < N)
            ids = starts[mask]//768
            assert len(ids) > 100
            with np.load(f289/'Both-report.npz') as f:
                equal(src[:N][mask], f['ids'][ids])
                equal(data['root'][:N*8].reshape(N, 8, -1)[mask], f['new'][ids])
                equal(read[:N][mask], f['nn'][ids])
        same_query = data['qwire'][N:]
        equal(same_query[::2], same_query[1::2])
        for k in ('pwire', 'root'):
            if k in data:
                p = data[k][8*N:].reshape(M, 2, 8, 1024)
                assert not np.any((p[:, 0] != p[:, 1]).any(2) & (np.arange(8) != cues[:, None]//64))
        expected = geometry(data)
        np.testing.assert_allclose(expected, sims[key], rtol=0, atol=1e-12)
        del data
    def grams(row):
        u = b''.join(map(pieces.__getitem__, row)).decode(errors='replace').casefold()
        return set(zip(u, u[1:], u[2:]))
    for i in range(TOTAL):
        q = grams(tail[i, 16:])
        for j, ids in enumerate(src[i]):
            p = grams(ids)
            assert sims['Trigram'][i, j] == len(p & q)/max(1, len(p | q))
    with np.load(out/'orders.npz') as f:
        orders = dict(f)
    assert set(orders) == set(SELECT) | {'priority'}
    def permutation(seed):
        rng = np.random.default_rng(seed)
        x = np.array([rng.permutation(8) for _ in range(N+M)])
        return x[np.r_[np.arange(N), N+np.arange(2*M)//2]]
    priority, random = permutation(3012), permutation(3011)
    equal(orders['priority'], priority)
    for key in (*KEYS, 'Trigram'):
        z = sims[key]
        assert np.isfinite(z).all()
        expected = [sorted(range(8), key=lambda j:(-z[i, j], priority[i, j])) for i in range(TOTAL)]
        equal(orders[key], np.array(expected)[None])
    equal(orders['Fixed'], np.tile([5, 4, 6, 3, 7, 2, 1, 0], (1, TOTAL, 1)))
    equal(orders['Recent'], np.tile(np.arange(7, -1, -1), (1, TOTAL, 1)))
    equal(orders['Random'], np.stack([random[:, (np.arange(8)+j)%8] for j in range(8)]))
    for k in (1, 2, 4):
        for j in range(8):
            assert np.all((orders['Random'][:, :, :k] == j).sum((0, 2)) == k)
    orders['Located'] = np.array([[j, *[d for d in range(7, -1, -1) if d != j]]
                                  for j in np.repeat(cues//64, 2)])[None]
    return orders


def fidelity(src, read, cues):
    def report(x, y):
        matches = (x == y)
        return dict(token=matches.mean(), block=(matches.sum(2) == 64).mean(),
                    slots=[matches[:, i].mean() for i in range(8)])
    a = src[N:].reshape(2*M, 512)
    b = read[N:].reshape(2*M, 512)
    keep = (a == b)[np.arange(2*M), cues.repeat(2)].reshape(M, 2)
    edits = (b[::2] != b[1::2])
    lost = (edits.sum(1) == 0).sum()
    edits[np.arange(M), cues] = False
    assert np.all(np.where(edits)[1]//64 == cues[np.where(edits)[0]]//64)
    return dict(text=report(src[:N], read[:N]), names=report(src[N:], read[N:]),
                cue_each=keep.mean(0), cue_both=keep.prod(1).sum(), extra_changes=edits.sum(),
                pairs_with_extra=(edits.sum(1) > 0).sum(), lost_difference=lost), keep


def hashes(record, use, body, tail):
    def pack(mask, data, suffix):
        earlier = data[mask].reshape(len(data), -1)
        x = np.column_stack([earlier, suffix]).astype('<u2', copy=False)
        return sha256(x.tobytes(order='C')).digest()
    for i, mask in enumerate(use):
        assert pack(mask, body[-len(mask):], tail[-len(mask):]) == record['ids_hash'][i].tobytes()
        other = mask[-2*M:].reshape(M, 2, 8)[:, ::-1].reshape(-1, 8)
        assert pack(other, body[N:], tail[N:]) == record['cross_hash'][i].tobytes()


def recount(y, use, k, targets, cues, restored, full):
    views, n, _ = use.shape
    mask = use[:, -2*M:].reshape(views, M, 2, 8)
    present = np.take_along_axis(mask, cues[None, :, None, None]//64, axis=3)[..., 0]
    change = (mask[:, :, 0] != mask[:, :, 1]).any(-1)
    equal(change, present.sum(2) == 1)
    left, right = y['names'], y['cross']
    assert left.shape == right.shape == (views, M, 2, 2)
    assert left.max() <= 0 and right.max() <= 0 and np.isfinite(left).all() and np.isfinite(right).all()
    equal(left[~change], right[~change])
    miss = ~present.any(2)
    equal(left[:, :, 0][miss], left[:, :, 1][miss])
    odds, swap = (x[..., 0]-x[..., 1] for x in (left, right))
    effect = -np.diff(odds, axis=2).squeeze(2)/2
    flipped = -np.diff(swap, axis=2).squeeze(2)/2
    location, direct = (effect-flipped)/2, (effect+flipped)/2
    win = (odds[..., 0] > 0) & (odds[..., 1] < 0)
    selected = present.all(2)
    both = selected & restored.all(1)
    good = both & win & ~change
    cases = dict(paired=win, retained=win & full, copied_retained=good & full,
                 switched=change, cue_both=selected)
    def row(ix):
        return dict(n=ix.sum(), full=full[ix].sum(),
                    **{key:v.mean(0)[ix].sum() for key, v in cases.items()})
    stats = row(np.ones(M, dtype=bool))
    ix = np.arange(M)
    groups = {g:row(v) for g, v in [('medium', ix < 128), ('far', (ix >= 128) & (ix < 256)),
                                    ('transfer', ix >= 256)]}
    slots = {str(j):row(cues//64 == j) for j in range(8)}
    macro = {key:np.mean([v[key]/v['n'] for v in slots.values() if v['n']]) for key in cases}
    stats.update(views=views, k=k, by_block=slots, groups=groups, macro=macro,
                 retained_fraction=(win & full).sum()/(views*full.sum()),
                 copied_fraction=(good & full).sum()/(views*full.sum()),
                 paired_copied=good.sum()/views, copied_both=both.sum()/views,
                 paired_switched=(win & change).sum()/views, cue_each=present.mean((0, 1)),
                 name_frequency=mask.mean((0, 1, 2)), new=(win & ~full).sum()/views,
                 median=np.median(effect.mean(0)), mean=effect.mean(), addressing=location.mean(),
                 content=direct.mean(), absolute_addressing=np.abs(location).mean(),
                 reversed=((odds[..., 0] < 0) & (odds[..., 1] > 0)).sum()/views)
    values = dict(names=win.mean(0), cue_both=selected.mean(0), copied_retained=(good & full).mean(0))
    if n == TOTAL:
        cost = y['cost']
        assert cost.shape == y['pred'].shape == (views, N, 32)
        assert cost.min() >= 0 and np.isfinite(cost).all() and y['pred'].max() < 10000
        stats.update(first=cost[:, :, 0].mean(), bits=cost.mean(), accuracy=(y['pred'] == targets).mean(),
                     text_frequency=use[:, :N].mean((0, 1)))
        values['bits'] = -cost.mean(0).mean(1)
    return stats, values


def comparisons(result, outcomes):
    contrasts = {N:[], M:[]}
    paired = result['paired']
    assert set(paired) == {f'Both{k}{d}' for k in (1, 2, 4) for d in ('Read', 'Exact')}
    for name, refs in paired.items():
        k, path = int(name[4]), name[5:]
        expected = {'Tail', 'Full', 'ReadAll', f'Recent{k}Exact', f'Both{k}Read', f'Both{k}Exact'}
        expected.update(f'{a}{k}{path}' for a in (*SELECT, 'Located'))
        assert set(refs) == expected-{name}
        for key, metrics in refs.items():
            assert set(metrics) == set(outcomes[key])
            for field, row in metrics.items():
                d = outcomes[name][field]-outcomes[key][field]
                contrasts[len(d)].append((row, d))
    for n, rows in contrasts.items():
        rng = np.random.default_rng(2931)
        x = np.stack([delta for _, delta in rows])
        trials = []
        for _ in range(50):
            indices = rng.integers(n, size=(100, n))
            weights = np.array([np.bincount(ix, minlength=n) for ix in indices], dtype='f8')
            trials.append((x @ weights.T) / n)
        bands = np.percentile(np.hstack(trials), [2.5, 97.5], axis=1)
        for (r, delta), b in zip(rows, bands.T, strict=True):
            check(r, dict(estimate=delta.mean(), ci95=b))


def validate(result, outcomes, full):
    def score(name):
        return outcomes[name]['bits'].mean()
    low = result['paired']
    assert score('Full') > score('Tail') and full.sum() >= 256
    assert not outcomes['Tail']['names'].any()
    checks = {}
    for arm in low:
        k, path = arm[4], arm[5:]
        arg = low[arm]
        competitors = [f'Recent{k}{path}', f'Recent{k}Exact', f'Random{k}{path}']
        lo = min(arg[r]['bits']['ci95'][0] for r in competitors+['Tail'])
        natural = bool(lo > 0 and 2*score(arm) >= score('Full')+score('Tail'))
        overlap = outcomes[arm]['copied_retained'].sum()
        win = bool(overlap >= .5*full.sum() and min(arg[r]['names']['ci95'][0] for r in competitors) > 0)
        fixed = arg[f'Fixed{k}{path}']
        beyond = bool(win and min(fixed[r]['ci95'][0] for r in ('names', 'cue_both')) > 0)
        checks[arm] = dict(cost=natural, recall=win, beyond_fixed=beyond,
                           decision='success' if natural and win else 'negative')
    check(result['verdicts'], checks)
    assert result['decision'] == checks['Both2Read']['decision']
    expected = {}
    for k in (0, 1, 2, 4, 8):
        positions = 32+64*k
        scan = 8192 if k in (1, 2, 4) else 0
        expected[str(k)] = dict(positions=positions, exact_bytes=positions*14//8,
                                read_bytes=1024*k+56, keys_scanned=scan, query=scan//8,
                                both_exact_cache=scan+952 if k else 56,
                                both_read_cache=scan+8248 if k else 56, root_fetch=1024*k)
    check(result['budgets'], expected)


def audit(out, f257, f258, f263, f284, f289, f293):
    result = provenance(out, (f257, f258, f263, f284, f289, f293))
    src, tail, targets, cues, pieces = cases(f257, f258, f293)
    with np.load(out/'live.npz') as f:
        read = f['ids']
    assert read.shape == src.shape and read.dtype == np.uint16 and read.max() < 10000
    opening, restored = fidelity(src, read, cues)
    check(result['opening'], opening)
    orders = rankings(out, f284, f289, f293, src, tail, cues, pieces, read)
    with np.load(f293/'results-Full.npz') as f:
        v = f['names']
        full = (v[:, 0, 0] > v[:, 0, 1]) & (v[:, 1, 0] < v[:, 1, 1])
    arms = dict(Tail=('Recent', 0, False), Full=('Recent', 8, False), ReadAll=('Recent', 8, True))
    for key in (*SELECT, 'Located'):
        for k in (1, 2, 4):
            for route in ('Read', 'Exact'):
                arms[f'{key}{k}{route}'] = (key, k, route == 'Read')
    assert arms.keys() == result['stats'].keys()
    assert set(result['raw']) == ({'live', 'similarities', 'orders'} |
                                  {'results-'+r for r in arms} | {'key-'+k for k in KEYS})
    outcomes = {}
    for name, (key, k, decoded) in arms.items():
        with np.load(out/f'results-{name}.npz') as f:
            data = dict(f)
        if name in ('Tail', 'Full'):
            with np.load(f293/f'results-{name}.npz') as a:
                for field in ('pred', 'cost', 'names'):
                    equal(data[field][0], a[field])
        use = orders[key].argsort(axis=2) < k
        hashes(data, use, read if decoded else src, tail)
        copied = restored if decoded else np.ones_like(restored)
        stats, outcomes[name] = recount(data, use, k, targets, cues, copied, full)
        check(result['stats'][name], stats)
    comparisons(result, outcomes)
    validate(result, outcomes, full)
    print('F301 independent CPU audit passed', result['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 8
    audit(*map(Path, sys.argv[1:]))
