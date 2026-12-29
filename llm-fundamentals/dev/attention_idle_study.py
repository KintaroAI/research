"""F203. CPU-only offline replay with foreground, background and storage records."""
import hashlib
import json
import operator
from pathlib import Path
import sys

import numpy as np

import attention_idle as a
import attention_idle_verify as verify

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00191-attention-idle.json'
F178 = HERE.parent/'tasks/00166-attention-replay.json'
CAPTURE = '7af652ae93cea115ff7af82f0f8e05fc534624c19510e6d7f445e6a39923ca45'
CASES = ('validation-1461', 'validation-1462', 'report-1461', 'report-1462')
FIELDS = ('out', 'final', 'retry', 'events', 'times')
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
                      ('attention_idle', 'attention_idle_verify', 'attention_idle_study',
                       'test_attention_idle')})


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
    return p @ x[:, 2]


def synthetic():
    z = np.zeros((384, 3, 64), dtype=np.float32)
    z[0, 1, 0], z[0, 2, 0], z[-1, 0, 0] = 20., 1., 8.
    known = np.exp(20.)/(np.exp(20.)+383.)
    early = a.replay(z, 'Immediate')['out'][-1, 0]
    delayed = a.replay(z, 'Idle')
    assert max(abs(early-known), abs(delayed['final'][0]-known)) < 1e-12
    rescue = float(early - delayed['out'][-1, 0])
    z = np.random.default_rng(203).standard_normal((8192, 3, 64), dtype=np.float32)
    sample = {arm: a.replay(z, arm) for arm in a.ARMS}
    coverage = []
    for arm in ('Idle', 'Overload'):
        visible = sample[arm]['events'][62:-1:2, a.I['visible']]
        coverage.extend([int((visible > 0).sum()), int((visible == 0).sum())])
    return rescue, verify.audit(z, sample, reference(z), a.work), min(coverage)


def rules():
    spec = load(SPEC)
    return spec['input'] + spec['control'] + spec['measurement']


def preflight(pack):
    rare, audit, coverage = synthetic()
    damage, native, suffix = [], 0., 0.
    manifest = load(pack/'manifest.json')
    for case in CASES:
        suffix = max(suffix, manifest['cases'][case]['future_error'])
        for h, (z, truth) in enumerate(heads(pack, case)):
            y = reference(z)
            native = max(native, float(abs(y-truth).max()))
            damage.append(float(abs(-y-truth).max()))
            if h == 0:
                altered = z.copy()
                altered[32*128:] *= -1
                for arm in a.ARMS:
                    original, changed = a.replay(z, arm), a.replay(altered, arm)
                    gap = abs(original['out'][:32]-changed['out'][:32]).max()
                    suffix = max(suffix, float(gap))
                    assert abs(original['out'][32:]-changed['out'][32:]).max() > .001
        print(case, 'worst native error so far', native)
    assert len(damage) == 64
    values = [(0,4), (0,len(damage)), (coverage,4), (min(damage),64), (rare,1), (native,64*64),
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


def quality(y, truth, stale):
    ref, score = truth[:, LATE], y[:, LATE]
    ratios = np.linalg.norm(ref-score, axis=-1)/np.maximum(np.linalg.norm(ref, axis=-1), 1e-12)
    h, p = np.unravel_index(int(np.argmax(ratios)), ratios.shape)
    return dict(all=rrmse(y, truth), late=rrmse(score, ref), late_n=len(LATE)*16,
                provisional_1k=rrmse(y[:, stale], truth[:, stale]),
                provisional_1k_n=int(len(stale)*16),
                layers=[rrmse(score[i:i+4], ref[i:i+4]) for i in range(0,16,4)],
                p95_relative=float(np.percentile(ratios, 95)),
                worst=dict(relative=float(ratios[h, p]), layer=int(h//4+1),
                           head=int(h%4+1), length=int(POS[LATE[p]]+1)))


def timing(times):
    active = times[:, :-1, :3].sum(2)
    def percentiles(x):
        return dict(zip(('median', 'p95'), map(float, np.percentile(x, [50,95])/1e3)))
    def total(col):
        return float(times[:, :, col].sum(1).mean()/1e6)
    return dict(active_us=percentiles(active), query_us=percentiles(times[:, :-1, 2]),
                inline_us=percentiles(times[:, :-1, 1]), active_ms=float(active.sum(1).mean()/1e6),
                gap_ms=total(3), retry_ms=total(4), drain_ms=total(5), diagnostic_ms=total(6),
                total_ms=float(times.sum((1,2)).mean()/1e6))


def accounting(events, arm):
    rows, before, end, final = events[:-1:2], events[-3], events[-2], events[-1]
    p, served, read = a.work(before)
    _, through_gap, with_retry = a.work(end)
    _, all_refine, all_read = a.work(final)
    retry = with_retry-read
    active = p + read + (served if arm == 'Immediate' else 0)
    units = dict(provisional=p, reading=read, refine=all_refine,
                 foreground=active, idle=through_gap if arm != 'Immediate' else 0,
                 drain=all_refine-through_gap, retry=retry, diagnostic=all_read-with_retry,
                 end_of_arrivals=p+read+served, after_last_gap=p+with_retry+through_gap,
                 matched=p+all_refine+read, all=p+all_refine+all_read)
    assert units['all'] == sum(units[k] for k in ('foreground','idle','drain','retry','diagnostic'))
    def col(name):
        return rows[:, a.I[name]]
    def value(row, name):
        return int(row[a.I[name]])
    raw_reads = value(before, 'slots')-value(before, 'summary_slots')
    coarse_rows = 128*value(final, 'eligible')
    key_rows = 128*value(final, 'done')
    traffic = dict(raw_writes=128*64*512, raw_routine_reads=raw_reads*512,
                   provisional_source=coarse_rows*512,
                   refinement_source=key_rows*(512+256)+8*value(final, 'done')*512,
                   extra_read=(value(end, 'slots')-value(before, 'slots'))*512,
                   diagnostic_read=256*512)
    return dict(units=units, raw_traffic_bytes=traffic, routine_slots=value(before, 'slots'),
                local_slots=raw_reads, retry_slots=value(end, 'slots')-value(before, 'slots'),
                diagnostic_slots=value(final, 'slots')-value(end, 'slots'),
                provisional_merges=value(final, 'plain_merges'), key_merges=value(final, 'key_merges'),
                refined=value(final, 'done'), queue_peak=int(col('queue').max()),
                peak_age=int(col('age').max()),
                oldest_pending_at_reads=int(col('age').max()+2) if col('queue').any() else 0,
                queue_at_gaps=list(map(int, col('queue')[7::8])),
                queue_after_gaps=list(map(int, events[15:-1:16, a.I['queue']])),
                queue_end=value(final,'queue'), hidden_peak=int(col('hidden').max()),
                late_mean_provisional=float(col('provisional_positions')[LATE].mean()),
                late_mean_hidden=float(col('hidden')[LATE].mean()),
                late_pending_reads=int(np.count_nonzero(col('queue')[LATE])),
                late_visible_reads=int(np.count_nonzero(col('visible')[LATE])),
                raw_peak_at_reads=int(col('raw_bytes').max()), peak_bytes=value(final, 'peak_bytes'),
                final_raw_bytes=value(final,'raw_bytes'), final_live_bytes=value(final, 'live_bytes'))


def compare(data):
    truth = data['truth']
    assert truth.shape == (16, 64, 64)
    old = data['Idle_events'][0, :-1:2, a.I['provisional_positions']]
    stale = LATE[old[LATE] >= 1024]
    assert len(stale) >= 8
    stats = {}
    for arm in a.ARMS:
        events = data[arm+'_events']
        assert np.all(events == events[0])
        q = quality(data[arm+'_out'], truth, stale)
        if arm in ('Idle', 'Overload'):
            on = events[0, 2*LATE, a.I['visible']] > 0
            assert min(on.sum(), (~on).sum()) >= 6
            with_keys, without = LATE[on], LATE[~on]
            q['visible'] = {k:rrmse(data[k+'_out'][:, with_keys], truth[:, with_keys])
                            for k in (arm, 'Immediate', 'Never')}
            q['no_keys'] = rrmse(data[arm+'_out'][:, without], truth[:, without])
            assert np.array_equal(data[arm+'_out'][:, without], data['Never_out'][:, without])
        stats[arm] = dict(quality=q, timing=timing(data[arm+'_times']),
                          accounting=accounting(events[0], arm),
                          final=rrmse(data[arm+'_final'], truth[:, -1]),
                          before_last_gap=rrmse(data[arm+'_out'][:, -1], truth[:, -1]))
    assert np.array_equal(data['Idle_out'], data['Archive_out'])
    assert np.array_equal(data['Drop_out'], data['Never_out'])
    assert all(np.array_equal(data[arm+'_final'], data['Immediate_final'])
               for arm in ('Idle', 'Overload', 'Archive'))
    exact = float(abs(data['Archive_retry']-truth[:, -1]).max())
    assert exact <= 1e-10
    q = {k:r['quality']['late'] for k,r in stats.items()}
    costs = {k:r['accounting']['units'] for k,r in stats.items()}
    assert len(set(c['matched'] for k,c in costs.items() if k not in ('Never','Drop'))) == 1
    assert stats['Idle']['accounting']['late_pending_reads'] == 33
    assert stats['Overload']['accounting']['queue_after_gaps'][-1] == 14
    assert costs['Idle']['drain'] == 0 and costs['Overload']['drain'] > 0
    assert len(set(r['accounting']['routine_slots'] for r in stats.values())) == 1
    saved = 1. - costs['Idle']['foreground']/costs['Immediate']['foreground']
    direct = costs['Immediate']['foreground'] - costs['Immediate']['provisional']
    ratio = stats['Idle']['accounting']['peak_bytes']/stats['Immediate']['accounting']['peak_bytes']
    tests = dict(quality=q['Idle'] <= .25, near=q['Idle'] <= q['Immediate']+.01,
                 immediate_gain=q['Never']-q['Immediate'] >= .001,
                 idle_gain=q['Never']-q['Idle'] >= .001,
                 cheaper=saved > 0., storage=ratio <= 2.5)
    return dict(arms=stats, tests=tests, passes=all(tests.values()), retry_max_abs=exact,
                foreground_saved=saved, optimistic_direct_saved=1.-costs['Idle']['foreground']/direct,
                idle_peak_ratio=ratio, common_stale_packets=list(map(int, stale+1)))


def capture_case(pack, case):
    data = {'truth': []}
    for arm in a.ARMS:
        for k in FIELDS:
            data[arm+'_'+k] = []
    for h, (z, native) in enumerate(heads(pack, case)):
        truth = reference(z)
        assert np.max(abs(truth-native)) <= 1e-5
        data['truth'].append(truth)
        start = (CASES.index(case)*16+h) % len(a.ARMS)
        for arm in a.ARMS[start:]+a.ARMS[:start]:
            record = a.replay(z, arm)
            for k in FIELDS:
                data[arm+'_'+k].append(record[k])
    return {k:np.stack(v) for k,v in data.items()}


def audit_case(pack, case, data):
    worst, native_err = 0., 0.
    for h, (z, native) in enumerate(heads(pack, case)):
        records = {arm:{k:data[arm+'_'+k][h] for k in FIELDS} for arm in a.ARMS}
        worst = max(worst, verify.audit(z, records, data['truth'][h], a.work))
        native_err = max(native_err, float(abs(native-data['truth'][h]).max()))
    assert worst <= 1e-10 and native_err <= 1e-5, (case, worst, native_err)
    return dict(max_abs=worst, native=native_err, read_rows=16*64*len(a.ARMS))


def run(mode, out, prior):
    if not __debug__:
        raise RuntimeError('Keep setup and verification checks enabled')
    info = bind(prior)
    pack = prior/'pack'
    out.mkdir(parents=True, exist_ok=True)
    gate = out/'setup.json'
    if mode == 'preflight':
        setup = dict(info, observations=preflight(pack))
        write(gate, setup)
        check_setup(info, setup)
        return
    assert mode in ('run', 'verify')
    check_setup(info, load(gate))
    check = mode == 'verify'
    saved = load(out/'scores.json') if check else None
    results, audit = {}, {}
    for case in CASES:
        path = out/(case+'.npz')
        if check:
            assert digest(path) == saved['cases'][case]['sha256']
            with np.load(path, allow_pickle=False) as raw:
                data = dict(raw)
            audit[case] = audit_case(pack, case, data)
        else:
            data = capture_case(pack, case)
            np.savez(path, **data)
        assert all(np.isfinite(x).all() for x in data.values())
        r = dict(sha256=digest(path), **compare(data))
        if check:
            verify.primary(data, r)
        results[case] = r
        print(case, {k:round(v['quality']['late'], 6) for k,v in r['arms'].items()}, r['tests'])
    passed = all(results[f'report-{s}']['passes'] for s in (1461,1462))
    obj = dict(setup=digest(gate), columns=list(a.COLUMNS), cases=results,
               decision='success' if passed else 'negative')
    if check:
        assert saved == obj
        write(out/'audit.json', audit)
    write(out/('verified.json' if check else 'scores.json'), obj)
    print(mode, obj['decision'])


if __name__ == '__main__':
    run(sys.argv[1], *map(Path, sys.argv[2:]))
