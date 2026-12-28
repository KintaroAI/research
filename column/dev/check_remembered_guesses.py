"""C77 self-review. Reconstruct guesses from observed histograms and archived bits."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random

import check_one_vote as parent
from check_one_vote import Ballot,audit,check_state,previous,rebuild,ranking,relist

PAST = parent.PAST+parent.EXTRA
EXTRA = (7701,7702)
TASKS = ('Return','Novel','Changed')
NORMAL = ('Addresses','One','Guess')
ARMS = NORMAL+('BorrowOne','BorrowGuess')
PINS = {'summary':'b2e2783be03f320c4c47e811aa7c64bbd100fb26b32b1b177b4e8397ed5b8628',
        'evidence':'d31fcce209da325f563e10da66720be4a3a0a64f3c8b4440543e6f9ec75185b6'}


def regenerate(seed,task,item):
    entries = list(range(4))*2
    entries.sort()
    Random('changed-entry-'+str(seed)).shuffle(entries)
    assert entries==item['entries']
    if task!='Changed':
        return (*previous.regenerate(seed,task,item),task,None)
    layout = item['layout']
    def invert(row):
        edited = row.copy()
        for j in range(8):
            i,h = sorted([layout[j],layout[(j+1)%8]])
            if f'{row[i]}{row[h]}'==f'{entries[j]:02b}':
                edited[24+j] ^= 1
        return edited
    original = item['training'][:1024]+[''.join(map(str,invert(list(map(int,q)))))
                                        for q in item['training'][1024:]]
    rows,tests,layout = previous.regenerate(seed,'Return',dict(item,training=original))
    rows[1024:] = [invert(r) for r in rows[1024:]]
    tests[0] = [invert(r) for r in tests[0]]
    return rows,tests,layout,'Return',entries


class Remembered(Ballot):
    def __init__(self,signs):
        super().__init__()
        self.fallback = ''.join(map(str,signs))
        self.priority = True,True,4,4

    def votes(self):
        plain = super().votes()
        return ''.join(plain[k] if self.hist[k,0]+self.hist[k,1] else v
                       for k,v in enumerate(self.fallback))

    def update(self,bit,answer):
        super().update(bit,answer)
        self.priority = (*self.priority[:2],4-self.votes().count('.'),self.age+4)


def guessed(rec,rows,j,arm,cache):
    assert arm in ('BorrowGuess','Guess')
    bank = {k:Ballot() for k in range(276)}
    first = second = a_table = b_table = restored = installed = None
    start = sign = cleared = scans = 0
    matches = False
    checks,live = [],[]
    for t,(row,entry) in enumerate(zip(rows,rec['trace'][j],strict=True),1):
        testing = second and len(checks)<4
        head = max(bank,key=lambda k:bank[k].priority)
        challenger = first['leader'] if testing else min((k for k in bank if k!=head),key=lambda k:bank[k].priority[-1])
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
            table = a_table if arm=='Guess' else b_table
            ballot = bank[idx] = Remembered(table)
            restored = dict(counts=ballot.record(idx)[1],seen=0,table=ballot.votes(),reserve=0,demoted=False)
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


def assess(rec,stats,tests,live,layout,task,flags,entries,revisions):
    switches = {'B-before':(rec['stages']['1024']['before']['leaders'],tests[1])}
    for t in (1024,1032,1056,1152,1280,1408,1536):
        if t==1536:
            leaders = rec['end']['leaders']
        elif t%128==0:
            leaders = rec['stages'][str(t)]['after']['leaders']
        else:
            leaders = [[h[t][0][0],*h[t][1:]] for h in rec['trace']]
        switches[str(t)] = leaders,tests[previous.TASKS.index(task)]
    for k,batch in zip('ABC',tests,strict=True):
        switches[k] = rec['end']['leaders'],batch
    assert stats['frozen'].keys()==switches.keys()
    frozen = {}
    for k,(leaders,events) in switches.items():
        assert len(leaders)==8
        block = [audit.score(state,row,j) for j,state in enumerate(leaders) for row in events]
        audit.check_totals(stats['frozen'][k],block)
        frozen[k] = block
    for j,recorded in enumerate(stats['receivers']):
        table = rec['trace'][j][1024:]
        laws = [audit.PAIRS.index(tuple(sorted([layout[(j+h)%8],layout[(j+h+1)%8]]))) for h in range(3)]
        signs = ['1001' if x else '0110' for x in flags[j]]
        if entries:
            bits = list(signs[0])
            bits[entries[j]] = str(1-int(bits[entries[j]]))
            signs[0] = ''.join(bits)
            assert tuple(map(int,bits)) in audit.RULES
        def exact(truth):
            return [i for i,(ids,vote,*_) in enumerate(table) if ids[0]==truth and vote==signs[laws.index(truth)]]
        key = laws[previous.TASKS.index(task)]
        detail = []
        for t in (1152,1280,1408):
            stage = rec['stages'][str(t)]
            k,bits,*_ = stage['before']['leaders'][j]
            correct = k==key and bits==signs[previous.TASKS.index(task)]
            covered = all(i in stage['links'][j] for i in audit.PAIRS[key])
            reserved = rec['decisions'][str(t)][j]['supported']
            removed = bool(rec['events'][j]['installed']) and correct and not covered
            detail.append(dict(exact=correct,kept=covered,protected=correct and reserved,evicted=removed))
        assert revisions[j]==detail
        won = exact(key)
        last = rec['end']['leaders'][j][:2]==[key,signs[previous.TASKS.index(task)]]
        if last:
            won.append(512)
        stable = None
        for q in range(512,-1,-1):
            if q not in won:
                break
            stable = q
        event = rec['events'][j]
        saved = event['first']['leader'] if event['first'] else None
        after = []
        if event['installed'] is not None:
            begin = max(1024,event['second']['scene']+4)
            after = [h[1] for h in rec['trace'][j][begin:] if h[0][0]==saved]
        expected = dict(errors=[sum(x[0] for x in live[j][1024:1024+n]) for n in (8,32,128,512)],
           frozen={k:sum(x[0] for x in test[256*j:256*j+256]) for k,test in frozen.items()},
           first=min(won,default=None),stable=stable,exact=last,ready=saved==laws[0] and 0 in exact(laws[1]),
           uses_A=len(exact(laws[0])),uses_B=len(exact(laws[1])),reentered=len(after),restored=after.count(signs[0]))
        assert recorded==expected,(j,recorded,expected)
    def flatten(i,k):
        return [v for h in live for v in h[i:k]]
    audit.check_totals(stats['lifetime'],flatten(0,1536))
    audit.check_totals(stats['prefix'],flatten(384,1024))
    assert set(stats['live'])=={'8','32','128','512'}
    for k,v in stats['live'].items():
        audit.check_totals(v,flatten(1024,1024+int(k)))
    return dict(early=flatten(1024,1056),late=flatten(1024,1536),final=frozen['1536']),sum(map(len,frozen.values()))


def trial(spec):
    name,item,summary = spec
    seed,task = name.split('-')
    rows,tests,layout,branch,entries = regenerate(seed,task,item)
    arms = ARMS if task=='Return' else NORMAL
    assert set(item['records'])==set(summary['stats'])==set(summary['revisions'])==set(arms)
    counts,events,cache = Counter(),{},{}
    for arm in arms:
        rec,stats = item['records'][arm],summary['stats'][arm]
        assert len(rec['events'])==len(rec['trace'])==len(stats['receivers'])==8
        assert set(rec['stages'])==set(map(str,range(128,1536,128)))
        assert set(rec['decisions'])==set(map(str,range(256,1536,128)))
        budget = Counter(dict(calls=24576,counts=270336,sorts=88,peak=276))
        live = []
        for j in range(8):
            verify = (guessed if arm.endswith('Guess') else
                      parent.minimal if arm.endswith('One') else previous.replay)
            samples,cost = verify(rec,rows,j,arm,cache)
            live.append(samples)
            budget.update(cost)
        assert dict(budget)==rec['budget']
        events[arm],n = assess(rec,stats,tests,live,layout,branch,item['signs'],entries,summary['revisions'][arm])
        counts.update(dict(live=12288,calls=24576,frozen=n,checks=budget['checks']))
    assert len(summary['comparisons'])==(10 if task=='Return' else 3)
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
        def stats(task,arm,part=False):
            result = Counter(n=0,lost=0,errors=0,test=0,early=0,installed=0)
            for i,j in product(seeds,range(8)):
                name = f'{i}-{task}'
                item = evidence[name]
                yes = item['records'][arm]['events'][j]['installed'] is not None
                if part and (not yes or (task=='Return' and item['signs'][j][0]==item['signs'][j][1])):
                    continue
                r = cases[name]['stats'][arm]['receivers'][j]
                flags = cases[name]['revisions'][arm][j]
                result.update(n=1,installed=int(yes),lost=int(yes and any(z['exact'] and not z['kept'] for z in flags)),
                              errors=r['errors'][3],early=r['errors'][1],test=r['frozen']['1536'])
            if part:
                del result['installed'],result['early']
            return dict(result)
        a,o,g = [stats('Return',arm) for arm in NORMAL]
        yes = g['installed']
        early = (yes>0 and g['early']<a['early'] and g['errors']<a['errors'] and g['test']<=o['test']
                 and max(g[k]-o[k] for k in ('early','errors'))<=yes)
        x,y = (stats('Return',arm,True) for arm in ('BorrowGuess','BorrowOne'))
        threshold = int(label=='earlier')
        paid = x['lost']+threshold<=y['lost'] and x['errors']+threshold<=y['errors'] and x['test']<=y['test']
        partial = {a:stats('Changed',a,True) for a in NORMAL}
        x0,y0 = [stats('Changed',arm) for arm in ('Guess','One')]
        nc = x0['installed']
        difference = x0['errors']-y0['errors']
        safe = difference<=nc and x0['test']<=y0['test']
        g0,o0 = [stats('Novel',arm) for arm in ('Guess','One')]
        nn = g0['installed']
        novel_safe = g0['errors']-o0['errors']<=nn and g0['test']<=o0['test']
        blocks[label] = dict(accepted=yes,changed=nc,novel=nn,early=early,paid=paid,
              borrow_guess=x,borrow_one=y,partial=partial,change_delta=difference,safe=safe,novel_safe=novel_safe)
    a,b = blocks.values()
    wins = (a['safe'] and b['safe'] and a['change_delta']+b['change_delta']<0)
    prevent = sum(v['partial']['Guess']['lost']-v['partial']['One']['lost'] for v in [a,b])<0
    valid = all(v['paid'] and v['early'] and v['novel_safe'] for v in [a,b])
    return dict(blocks=blocks,return_help=a['early'] and b['early'],forced=a['paid'] and b['paid'],
        fresh_evictions=b['borrow_one']['lost']>0,changed_help=wins,changed_prevention=prevent,
        novel_active=min(a['novel'],b['novel'])>0,recommend=wins and valid)


def anchors(folder,cases,evidence):
    for stem,digest in PINS.items():
        data = (folder/(stem+'.json')).read_bytes()
        assert sha256(data).hexdigest()==digest
        historical = json.loads(data)
        for seed,task,arm in product(PAST,('Return','Novel'),('Addresses','One','BorrowOne')):
            if task=='Novel' and arm=='BorrowOne':
                continue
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
        a = evidence[f'{seed}-Return']['records']['One']
        b = sample['records']['One']
        for arm,record in sample['records'].items():
            for j,event in enumerate(record['events']):
                assert a['trace'][j][:1025]==record['trace'][j][:1025]
                assert dict(event,restored=None)==dict(b['events'][j],restored=None)
                count = event['checks'][-1][0] if event['installed'] else 1536
                assert record['trace'][j][:count]==b['trace'][j][:count]
                if event['installed'] and arm.endswith('Guess'):
                    ref = sample['records'][arm[:-5]+'One']
                    assert record['trace'][j][count]==ref['trace'][j][count]
                if arm.startswith('Borrow') and sample['signs'][j][0]==sample['signs'][j][1]:
                    control = sample['records'][arm[6:]]
                    assert record['trace'][j]==control['trace'][j]
                    assert record['end']['digests'][j]==control['end']['digests'][j]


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
    print('Verified C75, signs, all alarms, votes, costs, ranking, decisions, predictions and gates',dict(counts))
    print(report['decision'])


if __name__=='__main__':
    main()
