"""F205. Matched exceptional-key budgets under frozen attention replay."""
import hashlib
import json
import operator
from pathlib import Path
import sys

import numpy as np

import exception_budget as a
import exception_budget_verify as verify
import exception_budget_pairs as pairs

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00193-exception-budget.json'
F178 = HERE.parent/'tasks/00166-attention-replay.json'
CAPTURE = '7af652ae93cea115ff7af82f0f8e05fc534624c19510e6d7f445e6a39923ca45'
CASES = ('validation-1461', 'validation-1462', 'report-1461', 'report-1462')
FIELDS = ('out', 'chosen', 'bank', 'events', 'ns')
POS = np.arange(127, 8192, 128)
LATE = np.arange(31, 64)
CMP = {'==': operator.eq, '<=': operator.le, '>': operator.gt, '>=': operator.ge}


def load(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def bind(prior):
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    old = load(prior/'setup.json')
    assert digest(prior/'setup.json') == load(prior/'verified.json')['setup']
    pack = prior/'pack'
    assert CAPTURE == old['capture'] == digest(pack/'manifest.json')
    manifest = load(pack/'manifest.json')
    assert digest(F178) == manifest['spec_sha256'] == old['spec_sha256']
    assert load(F178)['plan_sha256'] == digest(F178.with_suffix('.md'))
    for k, v in manifest['source'].items():
        assert digest(HERE/(k+'.py')) == v
    assert set(manifest['cases']) == set(CASES)
    for case, rec in manifest['cases'].items():
        assert case == f"{rec['split']}-{rec['seed']}"
        assert rec['row'] == (32 if case.startswith('report') else 0)
        for kind, shape in [('qkv', (4,4,8192,3,64)), ('outputs', (4,4,8192,64)),
                            ('text', (8192,))]:
            path = pack/f'{case}-{kind}.npy'
            assert digest(path) == rec['files'][kind]['sha256']
            x = np.load(path, mmap_mode='r', allow_pickle=False)
            assert x.shape == shape and x.dtype == (np.uint8 if kind == 'text' else np.float32)
    return dict(prior=digest(prior/'verified.json'), capture=CAPTURE,
                python=sys.version, numpy=np.__version__, spec_sha256=digest(SPEC),
                code={k:digest(HERE/(k+'.py')) for k in
                      ('exception_budget', 'exception_budget_verify', 'exception_budget_study','exception_budget_pairs',
                       'test_exception_budget')})


def heads(pack, case):
    x = np.load(pack/f'{case}-qkv.npy', mmap_mode='r', allow_pickle=False)
    y = np.load(pack/f'{case}-outputs.npy', mmap_mode='r', allow_pickle=False)
    for i in range(16):
        z = x[i//4, i%4].copy()
        native = y[i//4, i%4, POS].astype(np.float64)
        assert np.isfinite(z).all() and np.isfinite(native).all()
        yield z, native


def reference(z):
    # External scorer only. The scheduled reader receives one packet at a time.
    x = z.astype(float)
    positions = np.arange(127, len(x), 128)
    logits = x[positions, 0] @ x[:, 1].T / 8
    logits[np.arange(len(x))[None] > positions[:, None]] = -np.inf
    p = np.exp(logits-logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    assert np.max(abs(p.sum(1)-1.)) < 1e-12
    peak = np.full(len(positions), -1, dtype=np.int64)
    mass = np.zeros(len(positions))
    for i in range(2,len(positions)):
        peak[i] = p[i,:(i-1)*128].argmax()
        mass[i] = p[i,peak[i]]
    return p @ x[:,2], peak, mass


def synthetic():
    z = np.random.default_rng(205).standard_normal((8192,3,64), dtype=np.float32)
    sample = {arm:a.replay(z,arm,3) for arm in a.ARMS}
    return verify.audit(z,3,*reference(z),sample)


def rules():
    spec = load(SPEC)
    return spec['input'] + spec['control'] + spec['measurement']


def preflight(pack):
    audit = synthetic()
    positive, negative = pairs.controls()
    damage, native, suffix = [], 0., 0.
    manifest = load(pack/'manifest.json')
    for case in CASES:
        suffix = max(suffix, manifest['cases'][case]['future_error'])
        for h, (z, truth) in enumerate(heads(pack, case)):
            y, _, _ = reference(z)
            native = max(native, float(abs(y-truth).max()))
            damage.append(float(abs(-y-truth).max()))
            if h == 0:
                altered = z.copy()
                altered[32*128:] *= -1
                for arm in a.ARMS:
                    original, changed = a.replay(z, arm), a.replay(altered, arm)
                    for field in ('bank', 'chosen', 'events'):
                        assert np.array_equal(original[field][:32],changed[field][:32])
                    suffix = max(suffix,float(abs(original['out'][:32]-changed['out'][:32]).max()))
                    assert abs(original['out'][32:]-changed['out'][32:]).max() > .001
        print(case, 'worst native error so far', native)
    assert len(damage) == 64
    values = [(0,4), (0,len(damage)), (min(damage),64), (positive,3), (negative,3), (native,64*64),
              (suffix,4), (audit,len(a.ARMS))]
    return [dict(metric=g['metric'], group=g['group'], value=v, count=count)
            for g, (v,count) in zip(rules(), values, strict=True)]


def check_setup(info, setup):
    assert all(setup[k] == v for k, v in info.items())
    for g, r in zip(rules(), setup['observations'], strict=True):
        assert (g['metric'], g['group']) == (r['metric'], r['group'])
        assert r['count'] >= g['min_count'] and np.isfinite(r['value'])
        assert CMP[g['op']](r['value'], g['limit']), g


def rrmse(y, truth):
    assert truth.shape == y.shape and truth.size
    s = (truth**2).sum()
    assert s > 0.
    return float(np.sqrt(((y-truth)**2).sum()/s))


def timing(ns):
    def stats(x):
        median, p95 = np.percentile(x, [50,95])
        return dict(median_us=float(median/1e3), p95_us=float(p95/1e3),
                    mean_total_ms=float(x.sum(1).mean()/1e6))
    return dict(build=stats(ns[:,:,0]), query=stats(ns[:,:,1]), both=stats(ns.sum(2)))


def costs(arm, events):
    c = verify.copies(arm)
    rows = events[:, -1]
    # Only allocator comparisons depend on key or query ordering.
    for k, col in a.I.items():
        if k != 'allocation_comparisons':
            assert np.all(rows[:,col] == rows[0,col])
    r = dict(zip(a.COLUMNS,map(int,rows[0]),strict=True))
    cmp = float(rows[:,a.I['allocation_comparisons']].mean())
    r['allocation_comparisons'] = cmp
    ops = a.work(rows[0], c)
    # A temporary child folded immediately into its parent still paid for ranking.
    waste = dict(rejected_in_tournaments=r['distance_rows']-r['candidate_writes'],
                 candidates_only_in_carries=8*c*r['merges'],
                 unvoted_per_read_total=8*max(0,c-1)*r['root_reads'],
                 discarded_query_probes=r['probe_logits']-r['reused_logits'])
    traffic = dict(raw_writes=8192*512, local_reads=(r['slots']-16*r['root_reads'])*512,
                   mean_inputs=r['leaves']*128*512,
                   candidate_key_inputs=r['leaves']*128*256*bool(c),
                   leaf_gather=r['leaves']*8*c*512, index_read_bytes=8*r['address_reads'],
                   candidate_address_writes=8*r['candidate_writes'])
    # The first carry may overlap an old forest, a fresh leaf and its parent.
    # A later carry has at least one fewer old sibling still on the stack.
    overlap = max(j.bit_count()+1+j%2 for j in range(r['leaves']))
    return dict(**r, work=ops, units=sum(ops.values()), waste=waste,
                traffic_bytes=traffic, raw_peak=3*a.RAW,
                order_comparisons=r['candidate_writes']//2 if c == 2 else 0,
                peak_candidates_at_reads=int(events[0,:,a.I['roots']].max())*8*c,
                peak_candidates=overlap*8*c, peak_candidate_bytes=overlap*8*c*1024)


def movement(arm, bank, chosen):
    if verify.copies(arm) < 2:
        return {}
    alive = bank[...,0] >= 0
    winners = (bank[...,None] == chosen[...,None,:]).any(-1)
    quota = winners.reshape(*alive.shape,8,2).sum(-1)
    assert (quota[alive].sum(-1) == 8).all()
    same = (bank[:,1:] == bank[:,:-1]).all(-1) & alive[:,1:]
    changed = (chosen[:,1:] != chosen[:,:-1]).any(-1)
    moved = (quota[:,1:] != quota[:,:-1]).any(-1)
    return dict(two_slots=int((quota[alive] == 2).sum()),
                share_moved=float((quota[alive] == 2).mean()),
                eligible_repeats=int(same.sum()), changes=int((same & changed).sum()),
                quota_changes=int((same & moved).sum()))


def compare(data, controlled):
    truth, peak, mass = (data[k] for k in ('truth','peak','mass'))
    assert truth.shape == (16,64,64) and peak.shape == mass.shape == (16,64)
    # Both candidate sets and selected addresses were finalized before this scoring pass.
    ordered = np.argsort(-mass[:,LATE].ravel(),kind='stable')[:132]
    high = ordered//33, LATE[ordered%33]
    stats = {}
    for arm in a.ARMS:
        out, chosen, bank, events, ns = (data[arm+'_'+k] for k in FIELDS)
        match = peak[:,:,None,None]
        retained = (bank == match).any((2,3))
        reached = (chosen == match).any((2,3))
        assert not np.any(reached[:,LATE] & ~retained[:,LATE])
        layers = [rrmse(out[i:i+4,LATE],truth[i:i+4,LATE]) for i in range(0,16,4)]
        quality = dict(all=rrmse(out,truth), late=rrmse(out[:,LATE],truth[:,LATE]),
                       layers=layers, top=rrmse(out[high],truth[high]),
                       retained=int(retained[high].sum()), direct=int(reached[high].sum()),
                       direct_late=int(reached[:,LATE].sum()))
        stats[arm] = dict(quality=quality, allocation=movement(arm,bank,chosen),
                          costs=costs(arm,events), timing=timing(ns))
    assert len({r['costs']['slots'] for r in stats.values()}) == 1
    q = {k:r['quality'] for k,r in stats.items()}
    tests = {}
    for key in ('Key','Query'):
        pool = key+'Pool'
        v, base = q[pool],q[key+'Fixed']
        for rule in a.RULES:
            assert np.array_equal(data['KeyFixed_bank'], data[key+rule+'_bank'])
        assert stats[pool]['allocation']['two_slots'] == stats[key+'Shuffle']['allocation']['two_slots']
        gains = {rule:1.-v['late']/max(q[key+rule]['late'],1e-30)
                 for rule in ('Fixed','Random','Shuffle')}
        checks = dict(ceiling=v['late'] <= .25, pooled=min(gains.values()) >= .02,
                      baselines=v['late'] <= min(q[x]['late'] for x in ('Time16','Immediate')),
                      peaks=v['top'] <= base['top']+.01, hits=v['direct'] >= base['direct'],
                      retrieval=min(controlled[pool][m] for m in ('clustered','spread')) >= 58)
        tests[pool] = dict(checks=checks, gains=gains, passes=all(checks.values()))
    return dict(late_n=528, top_n=132, top_min=float(mass[high].min()),
                top_median=float(np.median(mass[high])), top_max=float(mass[high].max()),
                arms=stats, tests=tests)


def capture_case(pack, case):
    data = {k:[] for k in ('truth','peak','mass')}
    for arm in a.ARMS:
        for k in FIELDS:
            data[arm+'_'+k] = []
    for h,(z,native) in enumerate(heads(pack,case)):
        begin = (CASES.index(case)*16+h) % len(a.ARMS)
        for arm in a.ARMS[begin:]+a.ARMS[:begin]:
            r = a.replay(z,arm,h)
            for k in FIELDS:
                data[arm+'_'+k].append(r[k])
        y, peak, mass = reference(z)
        assert np.max(abs(y-native)) <= 1e-5
        for k,val in zip(('truth','peak','mass'),(y,peak,mass)):
            data[k].append(val)
    return {k:np.stack(v) for k,v in data.items()}


def audit_case(pack,case,data):
    worst, source = 0.,0.
    for h,(z,native) in enumerate(heads(pack,case)):
        records = {arm:{k:data[arm+'_'+k][h] for k in FIELDS} for arm in a.ARMS}
        worst = max(worst, verify.audit(z,h,data['truth'][h],data['peak'][h],data['mass'][h],records))
        source = max(source,float(abs(native-data['truth'][h]).max()))
    assert worst <= 1e-10 and source <= 1e-5, (case,worst,source)
    return dict(max_abs=worst,native=source,rows=16*64*len(a.ARMS))


def archive(path, create, prior=None):
    if prior is None:
        data = create()
        np.savez(path, **data)
    else:
        assert digest(path) == prior
        with np.load(path,allow_pickle=False) as raw:
            data = dict(raw)
    assert all(np.isfinite(x).all() for x in data.values())
    return data


def run(mode,out,prior):
    if not __debug__:
        raise RuntimeError('Keep setup and verification checks enabled')
    info = bind(prior)
    pack = prior/'pack'
    out.mkdir(parents=True,exist_ok=True)
    gate = out/'setup.json'
    if mode == 'preflight':
        setup = dict(info,observations=preflight(pack))
        write(gate,setup)
        check_setup(info,setup)
        return
    assert mode in ('run','verify')
    check_setup(info,load(gate))
    check = mode == 'verify'
    saved = load(out/'scores.json') if check else None
    path = out/'pairs.npz'
    y = archive(path,pairs.collect,saved['pairs_sha256'] if check else None)
    controlled, err = pairs.assess(y,verify=check)
    pair_hash = digest(path)
    print('controlled retrieval',controlled)
    results, audit = {},dict(pair_gap=err)
    for case in CASES:
        path = out/(case+'.npz')
        data = archive(path,lambda: capture_case(pack,case),saved['cases'][case]['sha256'] if check else None)
        if check:
            audit[case] = audit_case(pack,case,data)
        r = dict(sha256=digest(path), **compare(data,controlled))
        if check:
            verify.primary(data,r,controlled)
        results[case] = r
        print(case,{k:round(v['quality']['late'],6) for k,v in r['arms'].items()},r['tests'])
    decisions = {arm:'success' if all(results[f'report-{s}']['tests'][arm]['passes']
                                      for s in (1461,1462)) else 'negative'
                 for arm in ('KeyPool','QueryPool')}
    obj = dict(setup=digest(gate),columns=list(a.COLUMNS),cases=results,
               pairs=controlled,pairs_sha256=pair_hash,decisions=decisions)
    if check:
        assert saved == obj
        write(out/'audit.json',audit)
    write(out/('verified.json' if check else 'scores.json'),obj)
    print(mode,decisions)


if __name__ == '__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
