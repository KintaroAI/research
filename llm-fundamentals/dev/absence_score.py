"""F109. Cross the rule allocating practice with the rule allocating access."""
from pathlib import Path
import json
import sys
import numpy as np
from learning_score import allowed, route

ARMS = ('Free', 'Table')
TESTS = (0,64,256,1024,4096,16384,65536)
P = 32
MARGIN = .03
CUTS = (0,512,1024,1536,2048,2304,2560,3072)
NAMES = ('S','Sio','G','Gio','end-S','end-G','H')
RANGES = {name:slice(lo,hi) for name,lo,hi in zip(NAMES,CUTS[:-1],CUTS[1:],strict=True)}
OLD = NAMES[:-1]


def probes(raw, masks, first):
    assert raw.shape == (3072,128,4) and np.isfinite(raw).all()
    suffix = raw[:,P:].mean(1,dtype=np.float64)/np.log(2)
    out = {}
    for name,mask in masks.items():
        who,cost = route(raw,mask)
        before = first.setdefault(name,(who,cost))
        orig,base = before
        fixed = suffix[np.arange(len(orig)),orig]
        out[name] = {}
        for k,s in RANGES.items():
            change = cost[s]-base[s]
            keep = fixed[s]-base[s]
            out[name][k] = dict(bpc=float(cost[s].mean()),delta=float(change.mean()),
                                fixed_delta=float(keep.mean()),winner_effect=float((change-keep).mean()),
                                changed=int(np.count_nonzero(who[s]!=orig[s])),
                                selected=np.bincount(who[s],minlength=4).tolist(),
                                child_bpc=suffix[s].mean(0).tolist())
    return out


def verdict(probe, stream, candidates):
    reference = probe['Free']['Free']
    status = {}
    for name in ARMS:
        own = probe[name][name]
        status[name] = dict(acquire=own['H']['delta']<=-MARGIN,
                            retain=all(own[k]['delta']<=MARGIN for k in OLD),
                            worst=max(own[k]['delta'] for k in OLD))
        status[name]['overall'] = status[name]['acquire'] and status[name]['retain']
    status['budget'] = bool(candidates<=3.2)
    status['online'] = stream['Table']['bpc']-stream['Free']['bpc'] <= MARGIN
    status['relative'] = {name:all(probe['Table'][name][k]['bpc']-reference[k]['bpc']<=MARGIN
                                  for k in NAMES) for name in ARMS}
    status['relative_pass'] = bool(status['budget'] and status['online']
                                         and all(status['relative'].values()))
    status['cheaper_alternative'] = status['relative_pass'] and status['Table']['overall']
    return status


def score(folder, until):
    first, online, points = {}, {}, {}
    with np.load(folder/'table.npz') as z:
        table, test = z['train'],z['test']
    cutoff = json.loads((folder/'00000'/'state.json').read_text())['provenance']['cutoff']
    masks = {arm:allowed(test,cutoff,arm) for arm in ARMS}
    train_masks = {arm:allowed(table,cutoff,arm) for arm in ARMS}
    test_cost = {k:float(masks['Table'][s].sum()/len(masks['Table'][s])) for k,s in RANGES.items()}
    entries = [n for n in sorted(set(TESTS).union(range(4096,until+1,4096))) if n<=until]
    for arm in ARMS:
        online[arm] = dict(prefixes=0,updates=np.zeros(4,dtype=int),loss=0.,seconds=0.)
    prev = changed = 0
    for step in entries:
        path = folder/f'{step:05}'
        info = json.loads((path/'state.json').read_text())
        assert info['end']==step and info['provenance']['cutoff']==cutoff
        if step:
            winners = {}
            for arm in ARMS:
                with np.load(path/(arm+'.npz')) as z:
                    active = train_masks[arm][prev:step]
                    chosen,raw,loss = z['winner'],z['prefix'],z['loss']
                    np.testing.assert_array_equal(np.isfinite(raw),
                                                   np.broadcast_to(active[:,:,None],raw.shape))
                    np.testing.assert_array_equal(raw.sum(2,dtype=np.float64).argmin(1),chosen)
                    assert len(chosen)==step-prev and np.isfinite(loss).all()
                    winners[arm] = chosen
                    r = online[arm]
                    r['loss'] += loss[:,P:].sum(dtype=np.float64)
                    r['seconds'] += z['seconds'].sum(dtype=np.float64)
                    r['prefixes'] += int(active.sum())
                    r['updates'] += np.bincount(chosen,minlength=4)
            changed += int(np.count_nonzero(winners['Free']!=winners['Table']))
        prev = step
        if step not in TESTS:
            continue
        result = points[str(step)] = dict(test={},stream={},different=changed)
        for arm in ARMS:
            raw = np.load(path/(arm+'-test.npy'))
            result['test'][arm] = probes(raw,masks,first)
            if step:
                r = online[arm]
                result['stream'][arm] = dict(bpc=float(r['loss']/step/96/np.log(2)),
                    updates=r['updates'].tolist(),prefixes=r['prefixes'],candidates=r['prefixes']/step,
                    forward_targets=r['prefixes']*P+step*128,seconds=float(r['seconds']))
        if not step:
            assert result['test']['Free']==result['test']['Table']
        else:
            result['checks'] = verdict(result['test'],result['stream'],result['stream']['Table']['candidates'])
        for arm in ARMS:
            own = result['test'][arm][arm]
            print(folder.name,step,arm,' '.join(f"{k} {own[k]['delta']:+.5f}" for k in NAMES),
                  result['stream'].get(arm,{}).get('updates',''))
    return dict(cutoff=cutoff, test_cost=test_cost, points=points)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    reports = {k:score(out/k, TESTS[-1]) for k in ('SG','GS')}
    for k, row in reports.items():
        print(k, row['points']['65536']['checks'])
    (out/'summary.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
