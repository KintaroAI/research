"""F209. Single-threaded CPU replay of projected moment summaries."""
from pathlib import Path
import operator
import sys

import numpy as np

import attention_idle_study as old
import attention_moments as m
import attention_moments_verify as verify


SPEC = Path(__file__).resolve().parent.parent/'tasks/00197-attention-moments.json'
FIELDS = ('out','variance','coeff','events','ns')
MATCH = {'Moment1': ('Time32','Time64'), 'Moment2': ('Time64','Time128')}
CMP = {'==':operator.eq,'<=':operator.le,'>':operator.gt}


def bind(prior, original):
    meta = old.bind(prior)
    assert old.digest(SPEC.with_suffix('.md')) == old.load(SPEC)['plan_sha256']
    prev = old.load(original/'verified.json')
    assert prev['setup'] == old.digest(original/'setup.json')
    setup = old.load(original/'setup.json')
    for key in ('capture','prior','spec_sha256'):
        assert setup[key] == meta[key]
    assert set(prev['cases']) == set(old.CASES)
    for k,r in prev['cases'].items():
        assert old.digest(original/(k+'.npz')) == r['sha256']
    return dict(spec_sha256=old.digest(SPEC),f203=old.digest(original/'verified.json'),
                source=meta,code={k:old.digest(Path(__file__).resolve().parent/(k+'.py'))
                for k in ('attention_moments','attention_moments_verify',
                          'attention_moments_study','test_attention_moments')})


def alternating(strength):
    z = np.zeros((512,3,64),dtype=np.float32)
    z[:,0,0] = 8.
    signs = np.tile([1.,-1.],128)
    z[:256,1,0] = signs*strength
    z[:256,2,1] = signs
    return z


def synthetic():
    z = alternating(1.)
    baseline = m.replay(z,'Time16')['out'][-1,1]
    signal = m.replay(z,'Moment1')['out'][-1,1]
    reverse = m.replay(z,'Reverse')['out'][-1,1]
    assert max(abs(signal-.4),abs(reverse+.4),abs(baseline)) <= 1e-12
    strong = alternating(8.)
    linear = m.replay(strong,'Linear')['out'][-1,1]
    bounded = m.replay(strong,'Moment1')['out'][-1,1]
    assert abs(linear-4.) <= 1e-12 and abs(bounded-8/34) <= 1e-12
    z[-1,0] = np.roll(z[-1,0],1)
    assert abs(m.replay(z,'Moment1')['out'][-1,1]) <= 1e-12
    rng = np.random.default_rng(209)
    z = rng.standard_normal((8192,3,64),dtype=np.float32)
    sample = {arm:m.replay(z,arm,3) for arm in m.ARMS}
    err = verify.audit(z,3,sample,m.count)
    suffix = 0.
    changed = z.copy()
    changed[4096:] *= -1
    tied = z[:512].copy()
    tied[:128,0] = 0.
    tied[:,1] = .125
    full = old.reference(tied)
    for arm,r in sample.items():
        other = m.replay(changed,arm,3)
        assert abs(other['out'][32:]-r['out'][32:]).max() > .001
        for k in ('out','variance','coeff','events'):
            suffix = max(suffix,float(abs(other[k][:32]-r[k][:32]).max()))
        err = max(err,float(abs(m.replay(tied,arm)['out']-full).max()))
    return dict(signal=float(signal-baseline),overshoot=float(linear-1.),bounded=float(bounded),
                suffix=suffix,audit=err)


def gates():
    spec = old.load(SPEC)
    return spec['input']+spec['control']+spec['measurement']


def preflight(pack,original):
    syn = synthetic()
    stale = native = 0.
    count = 0
    for case in old.CASES:
        with np.load(original/(case+'.npz'),allow_pickle=False) as backup:
            truth,baseline = backup['truth'],backup['Drop_out']
        assert truth.shape == baseline.shape == (16,64,64)
        assert np.isfinite(truth).all() and np.isfinite(baseline).all()
        for h,(z,ref) in enumerate(old.heads(pack,case)):
            full = old.reference(z)
            new = m.replay(z,'Time16',h)
            assert new['events'][-1,m.I['slots']] == 19232
            stale = max(stale,float(abs(new['out']-baseline[h]).max()),float(abs(full-truth[h]).max()))
            native = max(native,float(abs(full-ref).max()))
            count += 1
        print(case,'Time16 gap',stale,'native',native)
    assert count == 64
    obs = [(0,count),(stale,4096),(syn['signal'],1),(syn['overshoot'],1),(native,4096),
           (syn['suffix'],len(m.ARMS)),(syn['audit'],len(m.ARMS))]
    return dict(synthetic=syn,observations=[dict(metric=g['metric'],group=g['group'],value=v,count=n)
                for g,(v,n) in zip(gates(),obs,strict=True)])


def validate(meta,setup):
    assert all(setup[k] == v for k,v in meta.items())
    for g,v in zip(gates(),setup['observations'],strict=True):
        assert (v['metric'],v['group']) == (g['metric'],g['group'])
        assert v['count'] >= g['min_count'] and np.isfinite(v['value'])
        assert CMP[g['op']](v['value'],g['limit']), g


def collect(pack,case):
    data = {arm+'_'+field:[] for arm in m.ARMS for field in FIELDS}
    data['energy'] = []
    for h,(z,_) in enumerate(old.heads(pack,case)):
        order = (old.CASES.index(case)*16+h)%len(m.ARMS)
        for arm in m.ARMS[order:]+m.ARMS[:order]:
            r = m.replay(z,arm,h)
            for k in FIELDS:
                data[arm+'_'+k].append(r[k])
        data['energy'].append(np.square(z[old.POS,0].astype(float)/8).sum(1))
    return {k:np.stack(v) for k,v in data.items()}


def costs(arm,events,ns):
    g,r,width = m.layout(arm)
    for i in range(len(m.COLS)-1):
        assert (events[:,:,i] == events[0:1,:,i]).all()
    row = dict(zip(m.COLS,map(int,events[0,-1]),strict=True))
    row['fallbacks'] = int(events[:,-1,-1].max())
    work = m.count(arm,events[events[:,-1,-1].argmax(),-1])
    reads = row['root_reads']
    traffic = dict(raw_write=8192*512, raw_for_leaves=row['old']*128*512,
                   exact_local_read=(row['slots']-reads*g)*512,
                   calibration_query=128*64*4 if r and arm != 'Random' else 0,
                   query=64*64*4, node_write=(row['old']+row['merges'])*g*width*8,
                   merge_input=2*row['merges']*g*width*8, node_read=reads*g*width*8)
    # Node counts measure payload delivered once per read or merge. MassOnly
    # can skip the zV channels in the query even though the index stores them.
    if arm == 'MassOnly':
        traffic['node_read'] -= reads*g*64*8
    def times(x):
        return dict(mean_ms=float(x.sum(1).mean()/1e6),median_us=float(np.median(x)/1e3),
                    p95_us=float(np.percentile(x,95)/1e3))
    timing = dict(build=times(ns[:,:,0]),query=times(ns[:,:,1]),both=times(ns.sum(2)),
                  first_build_us=float(np.median(ns[:,0,0])/1e3))
    return dict(**row,work=work,traffic=traffic,timing=timing,peak_raw=3*m.RAW,
                peak_state_at_reads=int(events[0,:,m.I['state']].max()),
                variance_clamps_tested=row['corrections'],random_draws=64 if arm == 'Random' else 0)


def relative(y,truth):
    return np.linalg.norm(y-truth,axis=-1)/np.maximum(np.linalg.norm(truth,axis=-1),1e-12)


def quality(y,truth,hard):
    p = old.LATE
    rel = relative(y[:,p],truth[:,p])
    h,t = np.unravel_index(int(rel.argmax()),rel.shape)
    return dict(all=old.rrmse(y,truth),late=old.rrmse(y[:,p],truth[:,p]),
                hard=old.rrmse(y[hard],truth[hard]),
                layers=[old.rrmse(y[i:i+4,p],truth[i:i+4,p]) for i in range(0,16,4)],
                p95=float(np.percentile(rel,95)),p99=float(np.percentile(rel,99)),
                worst=dict(relative=float(rel[h,t]),layer=int(h//4+1),head=int(h%4+1),
                           length=int(old.POS[p[t]]+1)))


def projection(arm,data):
    if not m.layout(arm)[1]:
        return {}
    p = old.LATE
    z = data[arm+'_coeff']
    ratio = np.square(z[:,p]).sum(-1)/np.maximum(data['energy'][:,p],1e-12)
    assert ratio.max() <= 1.+1e-10
    missed = np.linalg.norm(z[:,p]-z[:,p-1],axis=-1)
    var = data[arm+'_variance'][:,p]
    v = var[var >= 0.]
    assert v.size == int(data[arm+'_events'][0,p,m.I['roots']].sum())*16*16
    return dict(energy=float(ratio.mean()),layers=[float(ratio[i:i+4].mean()) for i in range(0,16,4)],
                mean_projection_change=float(missed.mean()),groups=int(v.size),
                median_variance=float(np.median(v)),p95_variance=float(np.percentile(v,95)),
                max_variance=float(v.max()),fraction_over_one=float((v > 1.).mean()),
                max_bounded_scale=float((np.sqrt(v)/(1.+v*.5)).max()))


def compare(data,truth):
    rel = relative(data['Time16_out'][:,old.LATE],truth[:,old.LATE])
    worst = np.argsort(-rel.ravel(),kind='stable')[:132]
    hard = worst//33,old.LATE[worst%33]
    stats = {}
    for arm in m.ARMS:
        out = data[arm+'_out']
        stats[arm] = dict(quality=quality(out,truth,hard),projection=projection(arm,data),
                          cost=costs(arm,data[arm+'_events'],data[arm+'_ns']))
    q = {k:r['quality'] for k,r in stats.items()}
    w = {k:r['cost']['work'] for k,r in stats.items()}
    tests = {}
    for arm,(light,base) in MATCH.items():
        tests[arm] = dict(
            time16=q[arm]['late'] <= .97*q['Time16']['late'],
            larger=q[arm]['late'] <= .99*q[base]['late'],
            tail=q[arm]['p95'] <= 1.05*min(q['Time16']['p95'],q[base]['p95']),
            arithmetic=w[arm]['total'] <= w[base]['total'])
        tests[arm]['passes'] = all(tests[arm].values())
        tests[arm].update(comparator=base,read_comparator=light,
                          read_ratio=w[arm]['read']/w[light]['read'],
                          total_ratio=w[arm]['total']/w[base]['total'])
    p = old.LATE
    change = old.rrmse(data['Moment1_out'][:,p],data['Previous_out'][:,p])
    return dict(late_n=528,hard_n=132,arms=stats,tests=tests,previous_delta=change)


def audit(pack,case,data,truth):
    gap = native = 0.
    for h,(z,ref) in enumerate(old.heads(pack,case)):
        records = {arm:{k:data[arm+'_'+k][h] for k in FIELDS} for arm in m.ARMS}
        gap = max(gap,verify.audit(z,h,records,m.count))
        native = max(native,float(abs(truth[h]-ref).max()))
        q = z[127::128,0].astype(float)
        np.testing.assert_allclose(np.einsum('ij,ij->i',q,q)/64,data['energy'][h],atol=1e-12,rtol=0)
    assert gap <= 1e-10 and native <= 1e-5, (case,gap,native)
    return dict(max_abs=gap,native=native,rows=16*64*len(m.ARMS))


def run(mode,out,prior,original):
    if not __debug__:
        raise RuntimeError('Keep setup and verification checks enabled')
    meta = bind(prior,original)
    pack = prior/'pack'
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    if mode == 'preflight':
        gate = dict(meta,**preflight(pack,original))
        old.write(setup,gate)
        validate(meta,gate)
        return
    assert mode in ('run','verify')
    validate(meta,old.load(setup))
    check = mode == 'verify'
    saved = old.load(out/'scores.json') if check else None
    audits,results = {},{}
    for case in old.CASES:
        path = out/(case+'.npz')
        with np.load(original/(case+'.npz'),allow_pickle=False) as backup:
            truth = backup['truth']
        if check:
            assert old.digest(path) == saved['cases'][case]['sha256']
            with np.load(path,allow_pickle=False) as f:
                data = dict(f)
            audits[case] = audit(pack,case,data,truth)
        else:
            data = collect(pack,case)
            np.savez(path,**data)
        assert all(np.isfinite(x).all() for x in data.values())
        r = dict(sha256=old.digest(path),**compare(data,truth))
        if check:
            verify.primary(r,data,truth)
        results[case] = r
        print(case,{k:round(v['quality']['late'],6) for k,v in r['arms'].items()},r['tests'])
    decisions = {}
    for arm in MATCH:
        successes = sum(results[f'report-{s}']['tests'][arm]['passes'] for s in (1461,1462))
        decisions[arm] = ('negative','inconclusive','success')[successes]
    obj = dict(setup=old.digest(setup),columns=list(m.COLS),cases=results,decisions=decisions)
    if check:
        assert saved == obj
        old.write(out/'audit.json',audits)
    old.write(out/('verified.json' if check else 'scores.json'),obj)
    print(mode,decisions)


if __name__ == '__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
