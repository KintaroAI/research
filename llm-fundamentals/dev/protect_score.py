"""F113. Reconstruct prequential forecasts with one optional backup."""
from pathlib import Path
import json
import sys
import numpy as np
from protect_return import N, HISTORY, DURATION, OFFSETS, CLOCK, clocks, first_trial, alarm_time
from absence_score import RANGES, OLD

P = 32
LOG = np.log(2)
EPS = .03
GROUPS = dict(RANGES,Hio=slice(3072,3584))


def reduce(x):
    """Prefix evidence in bits, suffix in bits per character."""
    assert x.ndim==2 and x.shape[1]==128 and np.isfinite(x).all() and x.min()>=0
    return x[:,:P].sum(1,dtype=np.float64)/LOG, x[:,P:].mean(1,dtype=np.float64)/LOG


def original(data):
    raw, mask = data['originals'], data['mask']
    assert mask.shape==(len(raw),4) and np.isin(mask.sum(1),(2,4)).all()
    pre = raw[:,:P].sum(1,dtype=np.float64)
    who = np.where(mask,pre,np.inf).argmin(1)
    return who, reduce(raw[np.arange(len(raw)),:,who])


def assign(old, moving, backup, available, hurdle):
    """A decision can depend on the observed prefix and earlier keep actions only."""
    alternate = available & (backup[0]<moving[0])
    better = old[0]-np.where(alternate,backup[0],moving[0]) > hurdle
    choice = np.where(better,1+alternate.astype(int),0)
    losses = np.where(better,np.where(alternate,backup[1],moving[1]),old[1])
    # Hindsight bound, separate from every deployed score.
    oracle = np.minimum(moving[1],np.where(available,backup[1],np.inf))
    return losses, choice, oracle


def evaluate(data,state,groups,step=None,hurdle=2):
    who, old = original(data)
    online = step is None
    if online:
        old = tuple(x[HISTORY:] for x in old)
        assert alarm_time(who)==state['alarm']
        assert first_trial(data['moving'],data['trial'])==state['trial']
    moving = reduce(data['moving' if online else f'moving_{step}'])
    kept, active = clocks(state['alarm'],state['trial'])
    assert kept==state['kept'] and active==state['active']
    ready = np.arange(N) if online else np.full(len(who),step)
    saved = {n:reduce(data[f'saved_{n}']) for n in set(kept.values()) if n is not None}
    results = {}
    for k,n in kept.items():
        available = ready >= (active[k] if n is not None else N+1)
        results[k] = assign(old,moving,saved[n] if n is not None else moving,available,hurdle)
    if not online:
        for name,x in [('Original',old),('Moving',moving)]+[(f'Saved_{n}',v) for n,v in saved.items()]:
            results[name] = (x[1],np.zeros(len(who),int),x[1])
    scores = {}
    for name,(loss,choice,oracle) in results.items():
        sub = scores[name] = {}
        for group,s in groups.items():
            delta = loss[s]-results['None'][0][s]
            sub[group] = dict(bpc=float(loss[s].mean()),wins=int((choice[s]==2).sum()),
                              vs_none=float(delta.mean()),vs_original=float((loss[s]-old[1][s]).mean()),
                              helped=int((delta<0).sum()),hurt=int((delta>0).sum()),
                              oracle=float(oracle[s].mean()))
            if name in kept:
                assert sub[group]['helped']+sub[group]['hurt']<=sub[group]['wins']
    return scores


def gate(probes,online,state,policy):
    first,mid,last = [p['2'] for p in probes.values()]
    start = state['active'][policy]
    offset = OFFSETS[state['case']]
    plain = state['case']=='Plain'
    if plain:
        timely = start is None
    elif policy=='Store':
        timely = True
    else:
        timely = start is not None and offset<start<=offset+DURATION
    def cost(p,k,name=policy):
        return p[name][k]['bpc']
    d = dict(timely=timely,
             acquire=cost(mid,'Hio')<=cost(first,'Hio')-EPS,
             learn=mid[policy]['Hio']['vs_none']<=EPS,
             online=online[policy]['change']['vs_none']<=EPS,
             retain=cost(mid,'H')<=cost(first,'H')+EPS,
             **{'return':online[policy]['return']['bpc']<=online['Store']['return']['bpc']+EPS},
             old=all(p[policy][k]['vs_original']<=EPS for k in OLD for p in (mid,last)))
    d['pass'] = timely if plain else all(d.values())
    d['useful'] = (cost(mid,'H','None')>cost(first,'H','None')+EPS
                   and cost(mid,'H','None')>cost(mid,'H')+EPS)
    d['earlier'] = cost(mid,'H','Now')>cost(mid,'H')+EPS
    d['both'] = (cost(last,'H')<=cost(first,'H')+EPS
                 and cost(last,'Hio')<=cost(mid,'Hio')+EPS)
    return d


def charges(mask, state, key):
    # Count exact target evaluations for a cacheable deployment, excluding
    # reference probes and retrospective evaluations of unused candidates.
    start = state['active'][key]
    paid = 0 if start is None else N-start
    trials = (start or N)//CLOCK if key=='Trial' else 0
    if key in ('Recent','Trial'):
        writes = 1+(N-1 if start is None else start)//CLOCK
        if key=='Trial':
            writes = trials
    else:
        writes = int(start is not None)
    active = np.arange(N)>=(start if start is not None else N)
    # Prefix for each original invited, one full moving forward (also for
    # learning), plus prefix for active backups. Complete the actual winner.
    count = int(mask[HISTORY:].sum())
    return dict(writes=writes,active=paid,peak=int(key in ('Recent','Trial','Store') or bool(writes)),
                retained=int(start is not None),original_prefixes=count,trial_rows=trials*32,
                backup_prefixes=int(active.sum()),base_targets=count*P+N*128+paid*P+trials*32*128)


def calculate(out,order,name):
    folder = out/order/name
    state = json.loads((folder/'state.json').read_text())
    assert state['case']==name and state['order']==order
    lo = OFFSETS[name]
    hi = lo+DURATION
    periods = {'all':slice(N),'change':slice(lo,hi),'first':slice(lo,lo+CLOCK),
               'return':slice(hi,hi+CLOCK),'back':slice(hi,N)}
    with np.load(folder/'train.npz') as z:
        train = dict(z)
    online = evaluate(train,state,periods)
    counts = {k:charges(train['mask'],state,k) for k in online}
    _, old = original(train)
    x = tuple(v[HISTORY:] for v in old)
    moving = reduce(train['moving'])
    for k,tally in counts.items():
        start = state['active'][k]
        backup = moving if start is None else reduce(train['saved_'+str(state['kept'][k])])
        _,choice,_ = assign(x,moving,backup,np.arange(N)>=(N+1 if start is None else start),2)
        tally['extra_suffixes'] = int((choice!=1).sum())
        tally['targets'] = tally['base_targets']+96*tally['extra_suffixes']
    with np.load(folder/'test.npz') as z:
        held = dict(z)
    probes = {str(n):{str(h):evaluate(held,state,GROUPS,n,h) for h in (2,0)} for n in (lo,hi,N)}
    gates = {k:gate(probes,online,state,k) for k in online}
    return dict(online=online,probes=probes,gates=gates,offset=lo,charges=counts,
                kept=state['kept'],active=state['active'])


def run(out):
    cases = {o+'/'+k:calculate(out,o,k) for o in ('SG','GS') for k in OFFSETS}
    passed = {k:all(c['gates'][k]['pass'] for c in cases.values()) for k in cases['SG/Plain']['kept']}
    (out/'summary.json').write_text(json.dumps(dict(cases=cases,passed=passed),
                                                indent=2,allow_nan=False)+'\n')
    for name,r in cases.items():
        print(name,r['active'],r['gates']['Recent'])
    print('All cases',passed)


if __name__=='__main__':
    run(Path(sys.argv[1]))
