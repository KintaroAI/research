"""C75 self-review with audit ballots and independent reconstruction."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path

import check_borrowed_votes as previous
from check_borrowed_votes import Ballot,audit,check_state,rebuild,ranking,relist

PAST = previous.PAST+previous.EXTRA
EXTRA = (7501,7502,7503,7504)
TASKS = ('Return','Novel','Complement')
ARMS = ('Addresses','Borrow','BorrowOne','Recall','One')
PINS = {'summary':'1bb23c9cf0b9e4d099bcda493617efd54a65e082714cdf8e2644d8e8758ecca5',
        'evidence':'981fc1b9f0869e7639bfa386d7c7e4eaffa42cc6b5a846be6bfffa5b290caeeb'}


def regenerate(seed,task,item):
    if task!='Complement':
        return (*previous.regenerate(seed,task,item),task,item['signs'])
    def invert(row):
        return row[:24]+[1-v for v in row[24:]]
    original = item['training'][:1024]+[''.join(map(str,invert(list(map(int,q)))))
                                        for q in item['training'][1024:]]
    rows,tests,layout = previous.regenerate(seed,'Return',dict(item,training=original))
    rows[1024:] = [invert(r) for r in rows[1024:]]
    tests[0] = [invert(r) for r in tests[0]]
    return rows,tests,layout,'Return',[[1-u,v,w] for u,v,w in item['signs']]


def minimal(rec,rows,j,arm,cache):
    assert arm in ('BorrowOne','One')
    bank = {k:Ballot() for k in range(276)}
    first = second = a_table = b_table = restored = installed = None
    start = sign = cleared = scans = 0
    matches = False
    checks,live = [],[]
    for t,(row,entry) in enumerate(zip(rows,rec['trace'][j],strict=True),1):
        testing = second and len(checks)<4
        head = max(bank,key=lambda k:bank[k].priority)
        challenger = first['leader'] if testing else min((k for k in bank if k!=head),key=lambda k:bank[k].age)
        cell = bank[head]
        state = [head,cell.votes(),not cell.priority[0],int(sign>0)]
        assert entry==[[head,challenger],*state[1:]]
        live.append(audit.score(state,row,j))
        y = row[24+j]
        if testing:
            i,h = audit.PAIRS[challenger]
            forecast = a_table[2*row[i]+row[h]]
            checks.append([t,forecast,int(forecast==y)])
        if not second and live[-1][0]:
            scans += 1
            table = tuple(int(m>0) for m in cell.margin)
            if (cell.age>=32 and all(cell.margin) and sum(map(abs,cell.margin))==cell.age
                    and table in audit.RULES and (first is None or first['leader']!=head)):
                alarm = dict(scene=t,leader=head,seen=cell.age)
                if first is None:
                    first,a_table = alarm,table
                else:
                    second,b_table = alarm,table
                if t<=1408:
                    start = t-1
                    cleared += 192
        sign += 2*y-1
        for k in ([head] if testing else [head,challenger]):
            i,h = audit.PAIRS[k]
            bank[k].update(2*row[i]+row[h],y)
        if testing and len(checks)==4 and all(d[2] for d in checks):
            matches = True
            idx = first['leader']
            keep = set(audit.PAIRS[idx]+audit.PAIRS[second['leader']])
            active = sorted({v for k in bank for v in audit.PAIRS[k]}-keep)
            installed = sorted(list(keep)+active[:4-len(keep)])
            bank = rebuild(bank,installed)
            table = a_table if arm=='One' else b_table
            ballot = bank[idx] = Ballot()
            # Set the exact expected audit state directly, with no prior ages.
            ballot.age = ballot.reserve = 4
            ballot.margin = [2*v-1 for v in table]
            ballot.hist = Counter(enumerate(table))
            ballot.costs = [sum(u!=v for u,v in zip(rule,table,strict=True)) for rule in audit.RULES]
            ballot.priority = True,True,4,4
            restored = dict(counts=ballot.record(idx)[1],seen=4,table=ballot.votes(),reserve=4,demoted=False)
        if t%128==0 and t<1536:
            stage = rec['stages'][str(t)]
            check_state(bank,j,sign,stage['before'])
            if (j,start,t) not in cache:
                cache[j,start,t] = ranking(rows[start:t],j)
            scores = cache[j,start,t]
            assert scores==stage['scores'][j]
            gate = rec['decisions'][str(t)][j] if t>128 else None
            actual = relist(bank,scores['Adjusted'],'Support',gate)
            assert actual==stage['links'][j]
            bank = rebuild(bank,actual)
            assert len(bank)==stage['pairs']==6
            assert stage['sender_bins']==(0 if t==1408 else 192)
            check_state(bank,j,sign,stage['after'])
    check_state(bank,j,sign,rec['end'])
    assert rec['events'][j]==dict(first=first,second=second,checks=checks,accepted=matches,
                                  installed=installed,restored=restored)
    return live,dict(scans=scans,cleared_bins=cleared,checks=len(checks),
                     installed=int(bool(installed)),copies=int(bool(first)))


def trial(spec):
    name,item,summary = spec
    seed,task = name.split('-')
    rows,tests,layout,branch,flags = regenerate(seed,task,item)
    arms = ('Recall',) if task=='Complement' else ARMS
    assert set(item['records'])==set(summary['stats'])==set(arms)
    counts,events,cache = Counter(),{},{}
    for arm in arms:
        rec,stats = item['records'][arm],summary['stats'][arm]
        assert len(rec['events'])==len(rec['trace'])==len(stats['receivers'])==8
        assert set(rec['stages'])==set(map(str,range(128,1536,128)))
        assert set(rec['decisions'])==set(map(str,range(256,1536,128)))
        budget = Counter(dict(calls=24576,counts=270336,sorts=88,peak=276))
        live = []
        for j in range(8):
            verify = minimal if arm in ('One','BorrowOne') else previous.replay
            samples,cost = verify(rec,rows,j,arm,cache)
            live.append(samples)
            budget.update(cost)
        assert dict(budget)==rec['budget']
        events[arm],n = previous.assess(rec,stats,tests,live,layout,branch,flags)
        counts.update(dict(live=12288,calls=24576,frozen=n,checks=budget['checks']))
    assert len(summary['comparisons'])==(0 if task=='Complement' else 10)
    for b,a in combinations(arms,2):
        for key in ('early','early_strict','late','strict','final'):
            k = 'early' if key.startswith('early') else 'late' if key=='strict' else key
            table = Counter((x[0],y[0]) for x,y in zip(events[a][k],events[b][k],strict=True)
                            if not key.endswith('strict') or not (x[1] or y[1]))
            won,lost,both = table[0,1],table[1,0],table[1,1]
            assert summary['comparisons'][a+'-'+b][key]==dict(n=table.total(),saved=won,lost=lost,
                                                               current=lost+both,other=won+both)
    return counts


def decision(cases,evidence):
    blocks = {}
    for label,seeds in [('earlier',PAST),('fresh',EXTRA)]:
        def stats(task,arm,only_conflict=False):
            part = [r for i in seeds for j,r in enumerate(cases[f'{i}-{task}']['stats'][arm]['receivers'])
                    if not only_conflict or len(set(evidence[f'{i}-{task}']['signs'][j][:2]))==2]
            return (sum(r['errors'][1] for r in part),sum(r['errors'][3] for r in part),
                    sum(r['frozen']['1536'] for r in part))
        matches = True
        count = Counter()
        for i,t,j in product(seeds,TASKS,range(8)):
            sample = evidence[f'{i}-{t}']
            records = sample['records']
            ev = records['Recall']['events'][j]
            if t=='Complement':
                count['inverted'] += len(ev['checks'])==4
                continue
            if ev['installed']:
                count['accepted' if t=='Return' else 'false'] += 1
            if sample['signs'][j][0]==sample['signs'][j][1]:
                for key in ('trace','end'):
                    def select(arm):
                        item = records[arm][key]
                        return item[j] if key=='trace' else item['digests'][j]
                    matches &= select('One')==select('BorrowOne')
            elif t=='Return' and ev['installed']:
                count['conflicts'] += 1
        early,late,final = stats('Return','One')
        x,y,z = stats('Return','Recall')
        e,l,_ = stats('Return','Addresses')
        good = (early<e and late<l and final<=z and
                max(early-x,late-y)<=count['accepted'])
        _,live,probe = stats('Return','BorrowOne',True)
        _,live0,probe0 = stats('Return','Borrow',True)
        wrong = matches and count['conflicts']>0 and live<live0 and probe<=probe0
        _,live,probe = stats('Novel','One')
        _,live0,probe0 = stats('Novel','Recall')
        safe = live<=live0+count['false'] and probe<=probe0
        blocks[label] = dict(accepted=count['accepted'],false=count['false'],inverted=count['inverted'],
                             conflicts=count['conflicts'],enough=good,wrong=wrong,safe=safe)
    x,y = blocks.values()
    enough = x['enough'] and y['enough']
    return dict(blocks=blocks,sufficient=enough,prefer=enough and x['safe'] and y['safe'],
                wrong=x['wrong'] and y['wrong'],false_in_both=min(x['false'],y['false'])>0)


def anchors(folder,cases,evidence):
    for stem,digest in PINS.items():
        data = (folder/(stem+'.json')).read_bytes()
        assert sha256(data).hexdigest()==digest
        historical = json.loads(data)
        for seed,task,arm in product(PAST,('Return','Novel'),('Addresses','Recall','Borrow')):
            name = f'{seed}-{task}'
            if stem=='evidence':
                past,now = historical[name],evidence[name]
                assert past['records'][arm]==now['records'][arm]
                for k in ('test','layout','signs','training'):
                    assert past[k]==now[k]
            else:
                assert historical['cases'][name]['stats'][arm]==cases[name]['stats'][arm]
    for seed,task in product(PAST+EXTRA,TASKS):
        sample = evidence[f'{seed}-{task}']
        a = evidence[f'{seed}-Return']['records']['Recall']
        b = sample['records']['Recall']
        for record in sample['records'].values():
            for j,event in enumerate(record['events']):
                assert a['trace'][j][:1025]==record['trace'][j][:1025]
                if task=='Complement':
                    assert not any(z[2] for z in event['checks']) and not event['accepted']
                else:
                    assert dict(event,restored=None)==dict(b['events'][j],restored=None)
                    count = event['checks'][-1][0] if event['installed'] else 1536
                    assert record['trace'][j][:count]==b['trace'][j][:count]


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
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
    assert set(cases)==set(evidence)==set(files['cpu.json'])=={f'{s}-{t}' for s,t in product(PAST+EXTRA,TASKS)}
    for name,v in files['cpu.json'].items():
        assert set(v)==set(cases[name]['stats']) and all(0<x<float('inf') for x in v.values())
    anchors(args.base,cases,evidence)
    counts = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(trial,[(k,v,cases[k]) for k,v in evidence.items()]):
            counts.update(result)
    assert decision(cases,evidence)==report['decision']
    print('Verified C73, signs, all alarms, votes, costs, ranking, decisions, predictions and gates',dict(counts))
    print(report['decision'])


if __name__=='__main__':
    main()
