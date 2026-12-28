"""Self-review of C65 using a separate ballot reconstruction. No learner imports."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import check_learned_neighbors as audit

ARMS = ('Adjusted','Lag','Raw','Fixed','Shuffled','Open','Wide')
TASKS = ('Rhythm','Fair','AND','Hidden')
SEEDS = (6501,6502)
BASE = {'summary':'1fb6d45d50e28fa25eae7a66abc290201e7d08150312a8f797e7aaa73814b8ce',
        'evidence':'2a1b6d63cccc710c3992391a74ec55b058db7dbdfb43965166c496274f34d60f'}


def fair_population():
    """Post-run analytic check. Enumerate all equiprobable aligned fair scenes."""
    groups = {k:[[],[]] for k in ('Adjusted','NoTwin','Neither')}
    for originals in product((0,1),repeat=8):
        x,y = originals[:2]
        for decoys in product((0,1),repeat=8):
            population = originals+originals+decoys
            for key,omit in (('Adjusted',(0,)),('NoTwin',(0,8)),('Neither',(0,1,8,9))):
                high = 2*(sum(population)-sum(population[i] for i in omit)) > 24-len(omit)
                groups[key][high].append((x,x^y))
    return {k:128*sum(map(audit.covariance,bins))/65536 for k,bins in groups.items()}


def config(seed):
    rng = Random('layout-'+seed)
    order = rng.sample(range(24),24)
    fixed = [sorted(rng.sample(range(24),6)[:4]) for _ in range(8)]
    while True:
        perm = rng.sample(range(8),8)
        if all(i!=j for i,j in enumerate(perm)):
            break
    return dict(layout=order,fixed=fixed,permutation=perm,
                flips=[sorted(rng.sample(range(640),6)) for _ in range(8)])


def stream(seed, task, layout, strings, probe=None):
    rng = Random(('test-' if probe else 'learn-')+seed)
    assert len(strings) == (256 if probe else 640)
    rows = []
    for t,s in enumerate(strings):
        linked = probe.startswith('aligned') if probe else t < 384
        fair = probe.endswith('fair') if probe else task=='Fair'
        high = t%32 >= 16
        limits = ([16]*32 if fair else
                  [24 if high else 8]*16+[31 if high else 1]*8+[24 if high else 8]*8)
        bits = [int(rng.randrange(32)<p) for p in limits]
        if linked:
            bits[8:16] = bits[:8]
        ring = bits[24:] if task=='Hidden' else bits[:8]
        law = '0001' if task=='AND' else '0110'
        y = [int(law[2*ring[i-1]+ring[i%8]]) for i in range(1,9)]
        row = [bits[layout.index(k)] for k in range(24)]+y
        assert row == list(map(int,s))
        rows.append(row)
    return rows


def cov(samples):
    n = len(samples)
    return (n*sum(x*y for x,y in samples) -
            sum(x for x,_ in samples)*sum(y for _,y in samples))/max(n,1)


def strata(rows, j, bit, mode):
    groups = [[],[]]
    for r,g in zip(rows[:128],mode,strict=True):
        groups[g].append((r[bit],r[j+24]))
    return list(map(cov,groups))


def majority(rows, omitted):
    ids = set(range(24))-set(omitted)
    return [2*sum(r[i] for i in ids)>len(ids) for r in rows[:128]]


def scores(rows, layout, j, flipped, fresh, visible):
    values = audit.rank(rows,j,flipped)
    if not fresh:
        return values, []
    lag = [False]+majority(rows,[])[:-1]
    values['Lag'] = [sum(map(abs,strata(rows,j,h,lag))) for h in range(24)]
    if not visible:
        return values, []
    operands = (j,(j+1)%8)
    neither = majority(rows,[layout[i+k] for i,k in product(operands,[0,8])])
    expected = []
    for i in operands:
        sender, twin = layout[i],layout[i+8]
        masks = dict(Adjusted=majority(rows,[sender]), Lag=lag, Neither=neither,
                     Phase=[t%32>=16 for t in range(128)], NoTwin=majority(rows,[sender,twin]))
        signed = {key:strata(rows,j,sender,mask) for key,mask in masks.items()}
        assert sum(map(abs,signed['Adjusted'])) == values['Adjusted'][sender]
        expected.append(dict(sender=sender,copy=twin,signed=signed))
    return values,expected


def receiver(rec, info, rows, j, cfg, task, flipped, width, fresh, probes):
    order = cfg['layout']
    # Use only C32's rule-independent ballot and forecast checks. The hidden
    # flag skips its hard-coded AND recovery test. Rebuild recovery below.
    neutral = dict(receivers=[dict(alias=None,recovery=None,retained=None,errors=info['errors'])]*8)
    answers, cost = audit.audit_receiver(rec,neutral,rows,j,flipped,order,width,True)
    first, end = rec['snapshots']['384'][j], rec['snapshots']['640'][j]
    expected = dict(errors=sum(x[0] for x in answers[384:]),alias=None,recovery=None,retained=None)
    if task != 'Hidden':
        a,b = j,(j+1)%8
        law = '0001' if task=='AND' else '0110'
        truth = tuple(sorted((order[a],order[b])))
        key = audit.PAIRS.index(truth)
        # Decoys occupy positions 16..23 and have no original role.
        roles = {order.index(h)%8 for h in audit.PAIRS[first[0]] if order.index(h)<16}
        elapsed = None
        for t in range(384,641):
            if t == 640:
                pair, votes = end[:2]
            else:
                ids,votes,*_ = rec['trace'][j][t]
                pair = ids[0]
            if (pair,votes) != (key,law):
                elapsed = None
            elif elapsed is None:
                elapsed = t-384
        expected.update(alias=roles=={a,b} and first[0]!=key and first[1]==law,
                        retained=all(k in rec['links'][j] for k in truth),recovery=elapsed)
    if fresh:
        expected['fair'] = sum(audit.score(end,row,j)[0] for row in probes['broken_fair'])
    assert expected == info, (j,expected,info)
    return answers,cost


def compare(report, outcomes):
    for arm in ('Adjusted','Lag'):
        for k in set(ARMS)-{arm}:
            common = [(x[0],y[0]) for x,y in zip(outcomes[arm],outcomes[k],strict=True)
                      if x[1]+y[1]==0]
            a,b = (sum(v[i] for v in common) for i in (0,1))
            def frozen(name):
                return sum(r['fair'] for r in report['stats'][name]['receivers'])
            def live(name):
                return sum(x[0] for x in outcomes[name])
            assert report['checks'][arm][k] == dict(n=len(common),left=a,right=b,
                strict=a<b,live=live(arm)<live(k),fair=frozen(arm)<frozen(k))


def review(case):
    name, item, report = case
    seed, *_, label = name.split('-')
    fresh = int(seed) in SEEDS
    task = label if fresh else 'AND'
    arms = ARMS if fresh else audit.ARMS
    cfg = config(seed)
    assert item['config']==cfg
    rows = stream(seed,task,cfg['layout'],item['training'])
    probes = {k:stream(seed,task,cfg['layout'],v,k) for k,v in item['tests'].items()}
    assert set(probes)=={'aligned_fair','broken_fair','aligned_rhythm','broken_rhythm'}
    flips = cfg['flips'] if label=='flips' else [[]]*8
    rankings, diagnostic = zip(*(scores(rows,cfg['layout'],j,flips[j],fresh,task!='Hidden')
                                 for j in range(8)))
    if fresh:
        assert report['diagnostics']==([] if task=='Hidden' else list(diagnostic))
    assert set(report['stats'])==set(item['records'])==set(arms)
    count, outcomes = Counter(), {}
    for arm in arms:
        rec = item['records'][arm]
        stats = report['stats'][arm]
        keys = ('Lag','Raw') if arm=='Lag' else ('Adjusted','Raw')
        ranks = [{k:s[k] for k in keys} for s in rankings]
        assert rec['scores']==([] if arm=='Wide' else ranks)
        cost, histories = 0, []
        for j in range(8):
            if arm in ('Open','Wide'):
                expected = list(range(24))
            elif arm=='Fixed':
                expected = cfg['fixed'][j]
            else:
                source = cfg['permutation'][j] if arm=='Shuffled' else j
                rank = rankings[source]['Adjusted' if arm=='Shuffled' else arm]
                expected = sorted(sorted(range(24),key=lambda h:(-rank[h],h))[:4])
            assert rec['links'][j]==expected
            history, calls = receiver(rec,stats['receivers'][j],rows,j,cfg,task,flips[j],
                                      28 if arm=='Wide' else 2,fresh,probes)
            histories.append(history)
            cost += calls
        assert cost == stats['messages'] == (36864 if arm=='Wide' else 10240)
        count['messages'] += cost
        for key,left,right in [('calibration',0,128),('acquire',128,384),('broken',384,640)]:
            events = [x for h in histories for x in h[left:right]]
            audit.check_totals(stats[key],events)
            count['live'] += len(events)
        outcomes[arm] = events
        for phase,n in (('before','384'), ('after','640')):
            for key, scenes in probes.items():
                events = [audit.score(state,r,j) for j,state in enumerate(rec['snapshots'][n]) for r in scenes]
                audit.check_totals(stats['probes'][phase][key],events)
                count['frozen'] += len(events)
    if fresh:
        compare(report,outcomes)
    return count


def decisions(cases, result):
    for task in TASKS[:-1]:
        for arm in ('Adjusted','Lag'):
            wins = {other:True for other in ARMS if other!=arm}
            retain = True
            for seed in SEEDS:
                row = cases[f'{seed}-{task}']
                def kept(k):
                    return sum(x['retained'] for x in row['stats'][k]['receivers'])
                retain &= kept(arm)>=max(6,kept('Raw')+1)
                for k in wins:
                    test = row['checks'][arm][k]
                    wins[k] &= test['fair'] and test['strict'] and test['live']
            assert result[task][arm] == dict(beats=wins,retention=retain,passed=retain and wins['Raw'])
    signs = []
    for seed in SEEDS:
        operands = cases[f'{seed}-Rhythm']['diagnostics']
        signs.append(sum(1 for p in operands for x in p
                         if x['signed']['Phase'][0]>0 and x['signed']['Phase'][1]<0))
    assert result['positive_then_negative']==signs
    assert result['external']==(result['Rhythm']['Lag']['passed'] and not
                               result['Fair']['Lag']['passed'] and all(k>=12 for k in signs))
    assert result['adjusted_on_null']==result['Fair']['Adjusted']['passed']


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    files = {name:digest for digest,name in (line.split() for line in
             (args.out/'SHA256SUMS').read_text().splitlines())}
    assert set(files)=={'summary.json','cpu.json','evidence.json','comparison.html'}
    for name,digest in files.items():
        assert sha256((args.out/name).read_bytes()).hexdigest()==digest
    old = {f'{s}-visible-{k}' for s,k in product((3201,3202),('clean','flips'))}
    new = {f'{s}-{k}' for s,k in product(SEEDS,TASKS)}
    report = json.loads((args.out/'summary.json').read_bytes())
    data = json.loads((args.out/'evidence.json').read_bytes())
    times = json.loads((args.out/'cpu.json').read_bytes())
    assert set(data)==set(report['cases'])==set(times)==old|new
    for key,digest in BASE.items():
        raw = (args.base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        pinned = json.loads(raw)['cases']
        for k in old:
            if key=='summary':
                assert report['cases'][k]['stats']==pinned[k]['stats']
            else:
                assert data[k]==pinned[k]
    for k in data:
        assert set(times[k])==set(data[k]['records'])
        assert all(0 < cost < float('inf') for cost in times[k].values())
    for seed in SEEDS:
        assert data[f'{seed}-Rhythm']['tests']==data[f'{seed}-Fair']['tests']
    totals = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for count in pool.map(review,[(k,data[k],report['cases'][k]) for k in data]):
            totals.update(count)
    decisions(report['cases'],report['decision'])
    print('C34 anchors, fresh layouts, every group, forecast, rank and ballot verified',dict(totals))
    print('Decisions verified',report['decision'])
    print('Post-run check. Exact fair population scores at scale 128',fair_population())


if __name__ == '__main__':
    main()
