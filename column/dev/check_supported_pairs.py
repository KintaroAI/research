"""C69 independent reconstruction using only earlier audit code."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from check_reopen_links import (audit, old, Ballot, check_state, ranking, transition,
                                DATES, SEEDS as PRIOR)

FRESH = (6901,6902)
ARMS = ('Support','Always','Cumulative','Open')
TASKS = ('Hidden','Static','Changed')
PINS = {'summary':'c1f411c09ebb9753d2e03e2e09f823400012da0fdd85eba89ead1dcd889248a8',
        'evidence':'b16edcb66f38fc468e67b93549ce060176fafbc02df0ee59b888c7dcef8d1c3b'}


def training(seed,layout,task,encoded):
    rng = Random('learn-'+seed)
    assert len(encoded)==640
    rows = []
    for n,line in enumerate(encoded):
        draw = [int(rng.randrange(32)<16) for _ in range(32)]
        row = [draw[layout.index(k)] for k in range(24)]
        ring = draw[24:] if task=='Hidden' else draw[:8]
        offset = int(task=='Changed' and n>=384)
        row.extend(ring[i%8]^ring[(i+1)%8] for i in range(offset,offset+8))
        assert row==list(map(int,line))
        rows.append(row)
    return rows


def relist(bank,values,arm,decision):
    raw = sorted(range(24),key=lambda i:(-values[i],i))
    if decision is None:
        return list(range(24)) if arm=='Open' else sorted(raw[:4])
    best = max(bank,key=lambda k:bank[k].priority)
    pattern = bank[best]
    # A complete consistent rule has four nonzero margins and no opposing
    # labels in any bin. Check the resulting truth table by enumeration.
    legal = (all(pattern.margin) and sum(map(abs,pattern.margin))==pattern.age and
             tuple(int(m>0) for m in pattern.margin) in audit.RULES)
    required = set(audit.PAIRS[best]) if arm=='Always' or (legal and arm=='Support') else set()
    assert decision==dict(seen=pattern.age,errors=min(pattern.costs),supported=legal,
                          reserved=bool(required),override=bool(required-set(raw[:4])))
    return sorted(sorted(raw,key=lambda k:k not in required)[:24 if arm=='Open' else 4])


def replay(record,decisions,rows,j,arm):
    bank = {i:Ballot() for i in range(276)}
    sign = 0
    samples = []
    for t,(row,entry) in enumerate(zip(rows,record['trace'][j],strict=True),1):
        head = max(bank,key=lambda k:bank[k].priority)
        rival = min((k for k in bank if k!=head),key=lambda k:bank[k].age)
        first = bank[head]
        state = [head,first.votes(),not first.priority[0],int(sign>0)]
        assert entry==[[head,rival],*state[1:]]
        samples.append(audit.score(state,row,j))
        y = row[24+j]
        sign += 2*y-1
        for k in (head,rival):
            a,b = audit.PAIRS[k]
            bank[k].update(2*row[a]+row[b],y)
        if t in DATES:
            stage = record['stages'][str(t)]
            check_state(bank,j,sign,stage['before'])
            scores = ranking(rows[:t],j)
            assert scores==stage['scores'][j]
            keep = relist(bank,scores['Adjusted'],arm,None if t==128 else decisions[str(t)][j])
            assert keep==stage['links'][j]
            bank = {k:bank[k] if k in bank else Ballot() for k,(a,b) in enumerate(audit.PAIRS)
                    if a in keep and b in keep}
            assert len(bank)==stage['pairs']==(276 if arm=='Open' else 6)
            assert stage['sender_bins']==(192 if t<512 else 0)
            check_state(bank,j,sign,stage['after'])
    check_state(bank,j,sign,record['end'])
    return samples


def freeze(record,tests,report,changed):
    check = {'640':record['end']}
    for t,stage in record['stages'].items():
        for side in ('before','after'):
            if not changed or int(t)==512 or (int(t)==384 and side=='after'):
                check[t+'-'+side] = stage[side]
    assert check.keys()==report['frozen'].keys()
    out = {}
    for k,s in check.items():
        assert len(s['leaders'])==len(s['digests'])==8
        out[k] = [audit.score(state,row,j) for j,state in enumerate(s['leaders']) for row in tests]
        audit.check_totals(report['frozen'][k],out[k])
    assert len(report['receivers'])==8
    for j,r in enumerate(report['receivers']):
        assert r['frozen']=={k:sum(x[0] for x in a[256*j:256*j+256]) for k,a in out.items()}
    return out['640'],sum(map(len,out.values()))


def switched(record,rows,tests,layout,live,report):
    alternative = [layout[i%8] for i in range(1,9)]
    shifted = [r[:24]+[r[alternative[i]]^r[alternative[(i+1)%8]] for i in range(8)] for r in tests]
    for j,r in enumerate(report['receivers']):
        a,b = layout[j],layout[(j+1)%8]
        target = audit.PAIRS.index(tuple(sorted((a,b))))
        stale,conflicts = [], []
        for t in range(384,640):
            row = rows[t]
            ids,table,*_ = record['trace'][j][t]
            if ids[0]==target and table=='0110':
                stale.append(live[j][t][0])
            if (row[a]^row[b])!=row[24+j]:
                conflicts.append(live[j][t][0])
        assert (r['stale'],r['stale_errors'])==(len(stale),sum(stale))
        assert (r['disagree'],r['errors'])==(len(conflicts),sum(conflicts))
        assert r['access']==[transition(record,alternative,j,t) for t in (384,512)]
    return freeze(record,shifted,report,True)


def trial(params):
    name,item,summary = params
    seed,task = name.split('-')
    layout = old.config(seed)['layout']
    assert item['layout']==layout
    rows = training(seed,layout,task,item['training'])
    tests = old.stream(seed,task,layout,item['test'],'broken_fair')
    assert set(item['records'])==set(item['decisions'])==set(summary['stats'])==set(ARMS)
    assert set(summary['new'])==(set(ARMS) if task=='Changed' else set())
    assert set(summary['comparisons'])==set(ARMS[1:])
    forecasts, counts = {},Counter()
    for arm in ARMS:
        record,decisions = item['records'][arm],item['decisions'][arm]
        stats = summary['stats'][arm]
        assert record['budget']==dict(counts=98304,sorts=32,calls=10240,peak=276)
        assert set(record['stages'])==set(map(str,DATES))
        assert set(decisions)=={'256','384','512'} and all(len(x)==8 for x in decisions.values())
        assert len(record['trace'])==8 and len(stats['blocks'])==5
        live = [replay(record,decisions,rows,j,arm) for j in range(8)]
        counts.update(dict(live=5120,calls=10240,decisions=24))
        final,n = freeze(record,tests,stats,False)
        counts['frozen'] += n
        if task=='Changed':
            final,n = switched(record,rows,tests,layout,live,summary['new'][arm])
            counts['frozen'] += n
        for j,r in enumerate(stats['receivers']):
            assert r['errors']==[sum(x[0] for x in live[j][k:k+128]) for k in range(0,640,128)]
            assert r['access']==([] if task=='Hidden' else [transition(record,layout,j,t) for t in DATES])
        for k,block in enumerate(stats['blocks']):
            audit.check_totals(block,[x for v in live for x in v[128*k:128*k+128]])
        late = [x for v in live for x in v[384:]]
        audit.check_totals(stats['late'],late)
        audit.check_totals(stats['lifetime'],[x for v in live for x in v])
        forecasts[arm] = dict(late=late,final=final)
    for arm in ARMS[1:]:
        for key in ('late','strict','final'):
            period = 'final' if key=='final' else 'late'
            table = Counter((u[0],v[0]) for u,v in
                            zip(forecasts['Support'][period],forecasts[arm][period],strict=True)
                            if key!='strict' or not (u[1] or v[1]))
            a,b,c = table[0,1],table[1,0],table[1,1]
            expected = dict(n=table.total(),current=b+c,other=a+c,saved=a,lost=b)
            assert summary['comparisons'][arm][key]==expected
    return counts


def decision(cases):
    blocks = {}
    for name,seeds in [('earlier',PRIOR),('fresh',FRESH)]:
        def delta(task,other):
            result = Counter()
            for s in seeds:
                case = cases[f'{s}-{task}']
                strict = case['comparisons'][other]['strict']
                result['strict'] += strict['current']-strict['other']
                for arm,weight in [('Support',1),(other,-1)]:
                    stats = case['stats'][arm]
                    result['late'] += weight*stats['late']['errors']
                    result['life'] += weight*stats['lifetime']['errors']
                    result['final'] += weight*(case['new'] or case['stats'])[arm]['frozen']['640']['errors']
            return dict(result)
        def evictions(arm):
            return sum(a['before'] and not a['immediate'] for s in seeds
                       for r in cases[f'{s}-Static']['stats'][arm]['receivers'] for a in r['access'][1:])
        def solved(arm):
            return sum(r['access'][1]['end'] for s in seeds
                       for r in cases[f'{s}-Changed']['new'][arm]['receivers'])
        same = delta('Static','Cumulative')
        shift = delta('Changed','Cumulative')
        ok = solved('Support')>=solved('Cumulative') and solved('Support')>=len(seeds)*4
        ok &= shift['late']<=0 and shift['final']<=0
        no_harm = all(c['current']<=c['other'] for s in seeds for k in ('late','final')
                      for c in [cases[f'{s}-Static']['comparisons']['Cumulative'][k]])
        blocks[name] = dict(static=same,always=delta('Static','Always'),change=shift,safe=ok,
                            no_regression=no_harm,threats=evictions('Cumulative'),
                            evicted=evictions('Support'),learned=solved('Support'))
    steady = all(b['no_regression'] and b['evicted']==0 for b in blocks.values())
    steady &= all(v<0 for v in blocks['earlier']['static'].values())
    steady &= all(v<=0 for v in blocks['fresh']['static'].values())
    specific = all(b['always'][k]<0 for b in blocks.values() for k in ('late','final'))
    return dict(blocks=blocks,stationary=steady,specific=specific,
                fresh_opportunity=bool(blocks['fresh']['threats']),
                general=steady and blocks['earlier']['safe'] and blocks['fresh']['safe'])


def anchors(base,cases,evidence):
    for file,digest in PINS.items():
        raw = (base/(file+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        past = json.loads(raw)
        for seed,task,arm in product(PRIOR,('Hidden','Static'),('Open','Cumulative')):
            new = f'{seed}-{task}'
            old_case = new.replace('Static','Independent')
            if file=='summary':
                assert cases[new]['stats'][arm]==past['cases'][old_case]['stats'][arm]
            else:
                assert past[old_case]['records'][arm]==evidence[new]['records'][arm]
                for k in ('training','test','layout'):
                    assert past[old_case][k]==evidence[new][k]
    for seed,arm in product(PRIOR+FRESH,ARMS):
        x,y = (evidence[f'{seed}-{task}'] for task in ('Static','Changed'))
        assert x['decisions'][arm]['384']==y['decisions'][arm]['384']
        for a,b in zip(x['records'][arm]['trace'],y['records'][arm]['trace'],strict=True):
            assert a[:385]==b[:385]


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        raw = (args.out/name).read_bytes()
        assert name not in files and sha256(raw).hexdigest()==digest
        files[name] = json.loads(raw) if name.endswith('.json') else None
    assert set(files)=={'summary.json','cpu.json','evidence.json','comparison.html'}
    report,evidence = files['summary.json'],files['evidence.json']
    cases = report['cases']
    assert set(cases)==set(evidence)==set(files['cpu.json'])=={f'{s}-{t}' for s,t in product(PRIOR+FRESH,TASKS)}
    assert all(set(v)==set(ARMS) and all(0<x<float('inf') for x in v.values()) for v in files['cpu.json'].values())
    anchors(args.base,cases,evidence)
    counts = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(trial,[(k,v,cases[k]) for k,v in evidence.items()]):
            counts.update(result)
    assert decision(cases)==report['decision']
    print('Verified C68 anchors, streams, all votes, revisions, predictions and decisions',dict(counts))
    print(report['decision'])


if __name__=='__main__':
    main()
