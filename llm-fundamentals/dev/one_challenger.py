"""F110. Replay a frozen contest between four originals and selected later children."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from learning_score import allowed

STEPS = (64, 256, 1024, 4096, 16384, 65536)
ORDERS = ('SG', 'GS')
RULES = ('Table', 'Free')
METHODS = ('Original', 'Current', 'Most', 'Least', 'All')
GROUPS = ('S', 'Sio', 'G', 'Gio', 'end-S', 'end-G', 'H')
CUTS = (0, 512, 1024, 1536, 2048, 2304, 2560, 3072)
SPLITS = {k:slice(a,b) for k,a,b in zip(GROUPS,CUTS[:-1],CUTS[1:],strict=True)}
MARGIN = .03
WEIGHT_BYTES = 562176*4
TABLE_BYTES = (27**2 + 27**3)*2*8
P = 32


def practice(winners):
    """Use only the first 64 update IDs. The low index wins either type of tie."""
    assert winners.shape == (64,) and winners.min() >= 0 and winners.max() < 4
    counts = np.bincount(winners,minlength=4)
    return dict(counts=counts.tolist(), Most=int(counts.argmax()), Least=int(counts.argmin()))


def reduce(raw):
    assert raw.shape == (3072,128,4) and raw.dtype == np.float32
    assert np.isfinite(raw).all() and raw.min() >= 0
    return (raw[:,:P].sum(1,dtype=np.float64),
            raw[:,P:].mean(1,dtype=np.float64)/np.log(2))


def contest(prefix, eligible, chosen):
    """IDs 0..3 are originals. 4..7 are their current versions. No suffix input."""
    assert prefix.shape == (len(eligible),8) and eligible.shape[1] == 4
    assert np.isfinite(prefix).all() and eligible.any(1).all()
    empty = np.zeros_like(eligible)
    all_four = np.ones_like(eligible)
    original = np.column_stack((eligible,empty))
    masks = dict(Original=original, Current=np.column_stack((empty,eligible)),
                 All=np.column_stack((eligible,all_four)))
    for key in ('Most','Least'):
        masks[key] = original.copy()
        masks[key][:,4+chosen[key]] = True
    who = np.array([np.where(masks[k],prefix,np.inf).argmin(1) for k in METHODS],dtype=np.uint8)
    cost = np.array([masks[k].sum(1) for k in METHODS])
    return who, cost


def compare(who, cost, suffix):
    """Evaluate the prefix winners on 96 later targets and count changes of family or version."""
    idx = np.arange(len(suffix))
    bpc = suffix[idx,who]
    result = {}
    for j,key in enumerate(METHODS):
        groups = {}
        for name, s in SPLITS.items():
            delta = bpc[j,s]-bpc[0,s]
            groups[name] = dict(
                loss=float(bpc[j,s].mean()), delta=float(delta.mean()),
                vs_current=float((bpc[j,s]-bpc[1,s]).mean()),
                later=int(np.sum(who[j,s] >= 4)), switched=int(np.sum(who[j,s]%4 != who[0,s])),
                helped=int(np.sum(delta < 0)), hurt=int(np.sum(delta > 0)),
                selected=np.bincount(who[j,s],minlength=8).tolist(),
                candidates=float(cost[j,s].mean()))
        worst = max(GROUPS[:-1], key=lambda k:groups[k]['delta'])
        h = groups['H']
        gate = dict(acquired=h['delta'] <= -MARGIN, near_current=h['vs_current'] <= MARGIN,
                    retained=groups[worst]['delta'] <= MARGIN)
        result[key] = dict(groups=groups, worst=worst, checks=gate, passed=all(gate.values()),
                           prefixes=int(cost[j].sum()), forward_targets=int(cost[j].sum()*P+128*len(idx)))
    return result


def selection(row, who, chosen):
    distinct = int(np.sum(who[2,SPLITS['H']] != who[3,SPLITS['H']]))
    gap = row['Most']['groups']['H']['loss']-row['Least']['groups']['H']['loss']
    informative = bool(distinct and chosen['Most'] != chosen['Least'])
    return dict(different_on_H=distinct, gap=gap, informative=informative,
                beats_least=bool(informative and gap < 0))


def case_name(order, training, access):
    return '_'.join((order,training,access))


def sources(folder, training, steps):
    # Save content hashes, independent of file names, run times and git revision.
    with np.load(folder/'00064'/(training+'.npz')) as a:
        winner = a['winner']
    chosen = practice(winner)
    info = dict(practice=chosen, winners=sha256(winner.tobytes()).hexdigest(), probes={})
    snapshots = {}
    for step in (0,*steps):
        path = folder/f'{step:05}'
        record = json.loads((path/'state.json').read_text())
        assert record['end'] == step
        if step == 64:
            assert chosen['counts'] == record['arms'][training]['counts']
        raw = np.load(path/(training+'-test.npy'))
        info['probes'][str(step)] = sha256(raw.tobytes()).hexdigest()
        snapshots[step] = reduce(raw)
    return info, snapshots


def evaluate(folder, steps):
    record = json.loads((folder/'00000'/'state.json').read_text())['provenance']
    assert record['order'] == folder.name and record['seed'] == 2701
    cutoff = record['cutoff']
    with np.load(folder/'table.npz') as table:
        score = table['test']
    assert score.shape == (3072,2) and np.isfinite(score).all()
    source = dict(cutoff=cutoff,selector=sha256(score.tobytes()).hexdigest(),arms={})
    cases, decisions = {}, {}
    for train in RULES:
        info, snapshots = sources(folder,train,steps)
        chosen = info['practice']
        source['arms'][train] = info
        for access in RULES:
            key = case_name(folder.name,train,access)
            mask = allowed(score,cutoff,access)
            points = {}
            choices = []
            for step in steps:
                prefix, suffix = (np.column_stack((old,new)) for old,new in
                                  zip(snapshots[0],snapshots[step],strict=True))
                who, cost = contest(prefix,mask,chosen)
                choices.append(who)
                methods = compare(who,cost,suffix)
                points[str(step)] = dict(methods=methods,selection=selection(methods,who,chosen))
            decisions[key] = np.stack(choices)
            cases[key] = points
    assert source['arms']['Table']['probes']['0'] == source['arms']['Free']['probes']['0']
    return source, cases, decisions


def summarize(cases):
    rows = [cases[case_name(order,'Table','Table')]['65536'] for order in ORDERS]
    passed = {k:all(r['methods'][k]['passed'] for r in rows) for k in METHODS}
    informative = all(r['selection']['informative'] for r in rows)
    beats = all(r['selection']['beats_least'] for r in rows)
    return dict(passed=passed, informative=informative, beats_least=beats,
                credit_counts=passed['Most'] and informative and beats)


def run(base, out, until):
    steps = [v for v in STEPS if v <= until]
    weights = {k:WEIGHT_BYTES*n for k,n in zip(METHODS,(4,4,5,5,8),strict=True)}
    report = dict(steps=steps, methods=METHODS, storage=weights, table_bytes=TABLE_BYTES,
                  sizes={k:s.stop-s.start for k,s in SPLITS.items()}, inputs={}, cases={})
    routes = {}
    for order in ORDERS:
        source, cases, chosen = evaluate(base/order,steps)
        report['inputs'][order] = source
        report['cases'].update(cases)
        routes.update(chosen)
        row = cases[case_name(order,'Table','Table')][str(until)]
        print(order,'first 64',source['arms']['Table']['practice'])
        for k, item in row['methods'].items():
            print(k,'H',round(item['groups']['H']['loss'],6),'worst',item['worst'],
                  round(item['groups'][item['worst']]['delta'],6),item['checks'])
    if until == 65536:
        report['decision'] = summarize(report['cases'])
        print('Primary gates',report['decision'])
    else:
        print('Provisional only. Stopping at',until)
    out.mkdir(parents=True,exist_ok=True)
    summary, choices = out/'summary.json', out/'choices.npz'
    if summary.exists() or choices.exists():
        raise FileExistsError('Use a fresh directory')
    encoded = json.dumps(report,indent=2,allow_nan=False)+'\n'
    np.savez_compressed(choices,**routes)
    summary.write_text(encoded)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--until',type=int,choices=STEPS,default=STEPS[-1])
    a = p.parse_args()
    run(a.base,a.out,a.until)
