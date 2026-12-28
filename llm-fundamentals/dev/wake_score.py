"""F115. Hold the serving rule fixed while changing which copy learns."""
import json
import sys
from pathlib import Path

import numpy as np
from protect_return import DURATION, HISTORY, N, OFFSETS
from protect_score import GROUPS, OLD, LOG, EPS, assign, reduce, original

ARMS = ('None', 'Store', 'Always', 'Winner', 'Skip')
SIZE = 562176


def gates(case, name):
    arms = case['arms']
    arm = arms[name]
    other = arms['Always']
    b, m, e = arm['probes'].values()
    _, mid, end = other['probes'].values()
    if case['name']=='Plain':
        ok = case['alarm'] is None
        return dict(timely=ok,passed=ok,useful=False,wake=False)

    def val(a, k='H'):
        return a[k]['adaptive']

    t = case['alarm']
    checks = dict(
        timely=t is not None and case['offset'] < t <= case['offset'] + DURATION,
        acquire=val(m,'Hio') <= val(b,'Hio')-EPS,
        exchange=val(m,'Hio') <= val(mid,'Hio')+EPS,
        live=val(arm['online'],'change') <= val(other['online'],'change')+EPS,
        keep=max(val(m),val(e)) <= val(b)+EPS,
        retain=val(e,'Hio') <= val(m,'Hio')+EPS,
        matched=val(e,'Hio') <= val(mid,'Hio')+EPS,
        final=val(e) <= val(end)+EPS,
        old=all(val(p,k) <= p[k]['original']+EPS for p in (m,e) for k in OLD),
        first=val(arm['online'],'return') <= val(arms['Store']['online'],'return')+EPS,
        back=val(arm['online'],'back') <= val(other['online'],'back')+EPS)
    checks['passed'] = all(checks.values())
    checks['useful'] = min(val(end,'Hio')-val(mid,'Hio'), val(end,'Hio')-val(e,'Hio')) > EPS
    checks['wake'] = val(arms['Skip']['online'],'back')-val(arm['online'],'back') >= .01
    return {k:bool(v) for k,v in checks.items()}


def mixture(costs):
    """Start at equal odds. Only the observed past enters each prediction."""
    assert costs.ndim==3 and costs.shape[1]==96 and costs.shape[2] in (2,3)
    mass = np.zeros((len(costs),costs.shape[-1]),np.float64)
    prior = np.logaddexp.reduce(mass,axis=1)
    total = np.zeros(len(costs),np.float64)
    for t in range(96):
        mass -= costs[:,t]
        evidence = np.logaddexp.reduce(mass,axis=1)
        total += prior-evidence
        prior = evidence
    assert np.all(total <= (-mass).min(axis=1)+np.log(mass.shape[-1])+1e-10)
    return total/(LOG*96)


def serving(old, moving, saved, live, arm, slices, online):
    assert np.isfinite(moving).all() and moving.shape==saved.shape==old.shape
    assert np.isfinite(saved[live]).all()
    guard, choices, _ = assign(reduce(old), reduce(moving), reduce(saved), live, 2)
    adaptive = np.empty(len(old),np.float64)
    for use in (False,True):
        use_rows = live==use
        experts = (old,moving,saved) if use else (old,moving)
        if use_rows.any():
            adaptive[use_rows] = mixture(np.stack([x[use_rows,32:] for x in experts],axis=-1))
    better = live & (saved.sum(axis=1,dtype=np.float64)<moving.sum(axis=1,dtype=np.float64))
    result = {}
    for group, subset in slices.items():
        offered = live[subset]
        wins = int(better[subset].sum())
        n = int(len(offered))
        def average(a):
            return float(a[subset,32:].mean(dtype=np.float64)/LOG)
        result[group] = dict(original=average(old), moving=average(moving),
                             saved=float(saved[subset,32:][offered].mean(dtype=np.float64)/LOG)
                             if offered.any() else None,
                             adaptive=float(adaptive[subset].mean()),guard=float(guard[subset].mean()),
                             available=int(offered.sum()),wins=wins,
                             updates_m=(n-wins if arm in ('Winner','Skip') else n) if online else 0,
                             updates_s=wins if online and arm=='Winner' else 0)
    return result,int((choices==0).sum())


def intervals(lo):
    hi = lo + DURATION
    return dict(all=slice(N),change=slice(lo,hi),first=slice(lo,lo+64),last=slice(hi-64,hi),
                **{'return':slice(hi,hi+64)},tail=slice(N-64,N),back=slice(hi,N))


def evaluate(stream, tests, state, folder, arm, reference):
    t = state['alarm']
    kept = {'Store':0, 'None':None}.get(arm,state['kept']['Recent'])
    start = {'Store':0, 'None':None}.get(arm,t)
    diverge = t is not None and arm in ('Winner','Skip')
    off = OFFSETS[state['case']]
    stats = {}
    flags = {}
    probes = (off,off+DURATION,N)
    for step in (None,*probes):
        online = step is None
        data = stream if online else tests
        ids, _ = original(data)
        base = data['originals'][np.arange(len(ids)),:,ids]
        if online:
            base = base[HISTORY:]
        n = len(base)
        a = data['moving' if online else f'moving_{step}'].copy()
        b = a.copy() if kept is None else data[f'saved_{kept}'].copy()
        ready = np.arange(n) if online else np.full(n,step)
        live = np.zeros(n,bool) if start is None else ready>=start
        if diverge and online:
            raw = np.load(folder/arm/'online.npy')
            assert raw.shape==(N-t,128,2)
            a[t:],b[t:] = raw[:,:,0],raw[:,:,1]
        if diverge and not online and step>t:
            raw = np.load(folder/arm/f'test_{step:05}.npy')
            assert raw.shape==(n,128,2)
            a,b = raw[:,:,0],raw[:,:,1]
        slices = intervals(off) if online else GROUPS
        group, count = serving(base,a,b,live,arm,slices,online)
        if not diverge:
            label = arm if arm in ('None','Store') else 'Recent'
            prior = reference['online'] if online else reference['probes'][str(step)]['2']
            for k,x in prior[label].items():
                assert abs(group[k]['guard']-x['bpc'])<1e-10
        if online:
            training = group
            flags['old'] = count
        else:
            stats[str(step)] = group
    total = training['all']
    calls = int(stream['mask'][HISTORY:].sum())
    present = total['available']
    fixed = 32*calls + 128*(N+present)
    cost = dict(original_prefixes=calls,present=present,
                updates=total['updates_m']+total['updates_s'],targets=fixed+96*N,
                guard_targets=fixed+96*flags['old'],weights=4*SIZE*(5+int(present>0)),
                moments=8*SIZE*(1+int(present>0 and arm=='Winner')))
    return dict(online=training,probes=stats,cost=cost)


def score(up,out):
    ref = json.loads((up/'summary.json').read_text())['cases']
    cases = {}
    for order in ('SG','GS'):
        for name,off in OFFSETS.items():
            key = order+'/'+name
            p = up/key
            state = json.loads((p/'state.json').read_text())
            with np.load(p/'test.npz') as z:
                tests = dict(z)
            with np.load(p/'train.npz') as z:
                train = dict(z)
            arms = {k:evaluate(train,tests,state,out/key,k,ref[key]) for k in ARMS}
            case = cases[key] = dict(name=name,alarm=state['alarm'],snapshot=state['kept']['Recent'],
                                     offset=off,arms=arms)
            case['gates'] = {k:gates(case,k) for k in ('Always','Skip','Winner')}
            print(key,case['gates']['Winner'])
    def all_pass(k):
        return all(c['gates']['Winner'][k] for c in cases.values()
                   if k=='passed' or c['name']!='Plain')
    result = dict(cases=cases,passed=all_pass('passed'),useful=all_pass('useful'),wake=all_pass('wake'))
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
