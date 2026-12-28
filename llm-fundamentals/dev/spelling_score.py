"""F117. Two readings of one model versus two independent learners."""
import json
import sys
from pathlib import Path
import numpy as np

from protect_return import N, OFFSETS, DURATION, HISTORY
from protect_score import OLD, GROUPS, LOG, EPS, original
from wake_score import SIZE, intervals
from lock_map import LOCK, SYMBOLS

ARMS = ('Shared','Duplicate','Frozen')
MARK = [SYMBOLS.index(b) for b in SYMBOLS.translate(bytes.maketrans(b'io',b'oi'))]


def gates(case):
    arms = case['arms']
    if case['name']=='Plain':
        ok = case['alarm'] is None
        for key in ('probes','online'):
            for label,x in arms['Shared'][key].items():
                y = arms['Winner'][key][label]
                if key=='online':
                    ok &= abs(x['adaptive']-y['adaptive'])<1e-10
                else:
                    ok &= all(abs(x[k]['adaptive']-y[k]['adaptive'])<1e-10 for k in GROUPS)
        return {k:bool(ok) for k in ('passed','benefit','practice','cheap')}

    shared = arms['Shared']
    op,mid,end = shared['probes'].values()
    _,wm,we = arms['Winner']['probes'].values()
    _,dm,de = arms['Duplicate']['probes'].values()
    _,fm,fe = arms['Frozen']['probes'].values()

    def v(p,k):
        return p[k]['adaptive']

    d = dict(identified=case['lock']['accepted'] and case['lock']['permutation']==MARK,
             learned=v(mid,'Hio')<=v(op,'Hio')-EPS,
             retain=max(v(mid,'H'),v(end,'H'))<=v(op,'H')+EPS,
             both=v(end,'Hio')<=v(mid,'Hio')+EPS,
             older=all(v(p,k)<=p[k]['original']+EPS for k in OLD for p in (mid,end)),
             endpoints=all(v(p,k)<=v(w,k)+EPS
                           for p,w in ((mid,wm),(end,we)) for k in ('H','Hio')),
             live=all(v(shared['online'],k)<=v(arms['Winner']['online'],k)+EPS
                      for k in ('change','return','back')))
    d['passed'] = all(d.values())
    d['benefit'] = v(dm,'H')-v(mid,'H')>=EPS and v(de,'Hio')-v(end,'Hio')>=EPS
    d['practice'] = v(fm,'Hio')-v(mid,'Hio')>=EPS and v(fe,'H')-v(end,'H')>=EPS
    d['cheap'] = all(
        all(r['agree']<=r['adaptive']+.01 for r in p.values())
        and sum(r['fast'] for r in p.values())<=.9*sum(r['targets'] for r in p.values())
        for p in (mid,end))
    return {k:bool(v) for k,v in d.items()}


def cost(arm,alarm,wake):
    # The live forecasts include the saved model throughout discovery.
    if arm in ('Always','Winner') or alarm is None:
        prior = wake['arms'][arm if arm in ('Always','Winner') else 'Always']['cost']
        return dict(targets=prior['targets'],updates=prior['updates'],
                    weights=prior['weights'],moments=prior['moments'],
                    map_updates=0,map_targets=0,map_bytes=0)
    changed = LOCK if arm!='Duplicate' else 0
    return dict(targets=wake['arms']['Always']['cost']['targets'],
                updates=alarm+LOCK if arm=='Frozen' else N,
                weights=4*SIZE*5,moments=0 if arm=='Frozen' else 8*SIZE,
                map_updates=changed,map_targets=128*changed,map_bytes=27 if changed else 0)


def adaptive(parts):
    """Mean loss of the uniform mixture over the entire realized suffix."""
    # Successive conditional likelihood ratios telescope to this marginal.
    costs = np.column_stack([a[:,32:].sum(axis=1,dtype=np.float64) for a in parts])
    total = np.log(len(parts))-np.logaddexp.reduce(-costs,axis=1)
    assert (total<=np.min(costs,axis=1)+np.log(len(parts))+1e-9).all()
    return total/(96*LOG)


def agree(parts,counts):
    """Pay for every predictor on the crossing target. Stop on the next one."""
    prefix = np.column_stack([a[:,:32].sum(axis=1,dtype=np.float64) for a in parts])
    leader = prefix.argmin(axis=1)
    paid = np.full(len(counts),96)
    spent = np.zeros(len(counts),np.float64)
    odds = np.zeros_like(prefix)
    live = np.ones(len(counts),bool)
    index = np.arange(len(counts))
    for t in range(96):
        raw = np.column_stack([p[:,32+t] for p in parts])
        prior = np.logaddexp.reduce(odds,axis=1)
        odds -= raw
        mix = prior-np.logaddexp.reduce(odds,axis=1)
        spent += np.where(live,mix,raw[index,leader])
        favored = odds[index,leader]
        others = np.where(np.arange(len(parts))[None,:]==leader[:,None],-np.inf,odds)
        drop = live & (favored-others.max(axis=1)>=8*LOG)
        paid[drop] = t+1
        live[drop] = False
    prefix_cost = 32*(counts+len(parts)-1)
    return spent/(96*LOG),prefix_cost+96*len(parts),prefix_cost+96+(len(parts)-1)*paid


def scores(old,first,second,start,slices,counts=None):
    assert old.shape==first.shape and old.shape[1]==128 and 0<=start<=len(old)
    assert second.shape==old[start:].shape
    assert all(np.isfinite(a).all() and (a>=0).all() for a in (old,first,second))
    live = np.arange(len(old))>=start
    loss = np.empty(len(old))
    pair = np.full(len(old),np.nan)
    last = np.full(len(old),np.nan)
    loss[:start] = adaptive([old[:start],first[:start]])
    loss[start:] = adaptive([old[start:],first[start:],second])
    pair[start:] = adaptive([first[start:],second])
    last[start:] = second[:,32:].mean(1,dtype=np.float64)/LOG
    if counts is not None:
        assert start in (0,len(old))
        cost,total,fast = agree([old,first]+([] if start else [second]),counts)
    result = {}
    for k,s in slices.items():
        d = dict(adaptive=float(loss[s].mean()),
                 original=float(old[s,32:].mean(dtype=np.float64)/LOG),
                 first=float(first[s,32:].mean(dtype=np.float64)/LOG),
                 second=float(last[s][live[s]].mean()) if live[s].any() else None,
                 pair=float(pair[s][live[s]].mean()) if live[s].any() else None)
        if counts is not None:
            d.update(agree=float(cost[s].mean()),targets=int(total[s].sum()),fast=int(fast[s].sum()))
        result[k] = d
    return result


def pick(data):
    ids,_ = original(data)
    return data['originals'][np.arange(len(ids)),:,ids]


def read(path):
    return json.loads(path.read_text())


def reference(source):
    def only(values):
        return {k:{'adaptive':v['adaptive']} for k,v in values.items()}
    return dict(probes={n:only(p) for n,p in source['probes'].items()},online=only(source['online']))


def evaluate(root,up,wake):
    state = read(up/'state.json')
    t,snap,off = state['alarm'],state['kept']['Recent'],OFFSETS[state['case']]
    assert (t,snap,off)==(wake['alarm'],wake['snapshot'],wake['offset'])
    off_lock = t+LOCK if t is not None else N
    assert (t is None)==(state['case']=='Plain')
    case = dict(name=state['case'],offset=off,alarm=t,snapshot=snap,
                lock=read(root/'state.json')['lock'] if t is not None else None)
    arms = {a:reference(wake['arms'][a]) for a in ('Always','Winner')}
    arms.update({a:dict(probes={}) for a in ARMS})
    for a in arms:
        arms[a]['cost'] = cost(a,t,wake)
    with np.load(up/'train.npz') as z:
        old = pick(z)[HISTORY:]
        moving = z['moving']
        if t is not None:
            saved = z[f'saved_{snap}']
            np.testing.assert_array_equal(moving[t:],np.load(root/'moving.npy'))
            transformed = np.load(root/'xview.npy')
            assert transformed.shape==(N-off_lock,128,2)
    for a in ARMS:
        first = moving.copy()
        if t is None:
            second = first[N:]
        else:
            if a=='Frozen':
                first[off_lock:] = saved[off_lock:]
            extra = moving[off_lock:] if a=='Duplicate' else transformed[:,:,int(a=='Frozen')]
            second = np.vstack((saved[t:off_lock],extra))
        arms[a]['online'] = scores(old,first,second,t if t is not None else N,intervals(off))
    with np.load(up/'test.npz') as z:
        old = pick(z)
        counts = z['mask'].sum(axis=1)
        for n in (off,off+DURATION,N):
            mapped = t is not None and n>=off_lock
            if mapped:
                transformed = np.load(root/f'test_{n:05}.npy')
            for a in ARMS:
                first = z[f'saved_{snap}'] if mapped and a=='Frozen' else z[f'moving_{n}']
                second = first[len(first):]
                if mapped:
                    second = first if a=='Duplicate' else transformed[:,:,int(a=='Frozen')]
                p = scores(old,first,second,len(first)-len(second),GROUPS,counts)
                if not mapped:
                    for k,r in p.items():
                        assert abs(r['adaptive']-arms['Always']['probes'][str(n)][k]['adaptive'])<1e-10
                elif a!='Duplicate' and case['lock']['accepted'] and case['lock']['permutation']==MARK:
                    assert abs(p['H']['pair']-p['Hio']['pair'])<1e-10
                arms[a]['probes'][str(n)] = p
    case['arms'] = arms
    case['gates'] = gates(case)
    return case


def score(up,wake,out):
    cases = {}
    for k,w in read(wake/'summary.json')['cases'].items():
        cases[k] = evaluate(out/k,up/k,w)
        print(k,cases[k]['gates'],flush=True)
    assert set(cases)=={o+'/'+n for o in ('SG','GS') for n in OFFSETS}
    verdict = {k:all(c['gates'][k] for c in cases.values())
               for k in ('passed','benefit','practice','cheap')}
    (out/'summary.json').write_text(json.dumps(dict(cases=cases,**verdict),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
