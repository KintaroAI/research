"""C73 self-review using separate history, archived votes, routing and score reconstruction."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random

from check_rule_reset import audit,old,Ballot,check_state,ranking,relist,PRIOR,FRESH

PAST = PRIOR+FRESH+(7101,7102)
EXTRA = (7301,7302)
TASKS = ('Return','Stay','Novel')
ARMS = ('Reset','Probe','Addresses','Borrow','Blind','Recall')
PINS = {'summary':'2af4bc03b894a3f4e6778bacbb488fe3d7f254459c7995e511aaf003fa1f33ec',
        'evidence':'445b27e200a6a2d786281587e860379bf6cbf247be655bfd9c30c4073d8d1c93'}


def regenerate(seed,task,item):
    layout = old.config(seed)['layout']
    assert item['layout']==layout and len(item['training'])==1536
    order = list(range(8))
    Random('operators-'+seed).shuffle(order)
    flags = [list(map(int,f'{k:03b}')) for k in order]
    assert flags==item['signs']
    rng = Random('learn-'+seed)
    def targets(r,offset):
        return [int(r[layout[k%8]]!=r[layout[(k+1)%8]])^flags[k-offset][offset]
                for k in range(offset,offset+8)]
    rows = []
    for n,line in enumerate(item['training']):
        draw = [int(rng.randrange(32)<16) for _ in range(32)]
        x = [draw[layout.index(k)] for k in range(24)]
        shift = 0 if n<384 else 1 if n<1024 else TASKS.index(task)
        row = x+targets(x,shift)
        assert row==list(map(int,line))
        rows.append(row)
    probes = old.stream(seed,'Fair',layout,item['test'],'broken_fair')
    tests = [[r[:24]+targets(r,z) for r in probes] for z in range(3)]
    return rows,tests,layout


def rebuild(bank,keep):
    return {k:bank[k] if k in bank else Ballot() for k,(a,b) in enumerate(audit.PAIRS)
            if a in keep and b in keep}


def replay(rec,rows,j,arm,cache=None):
    if cache is None:
        cache = {}
    bank = {k:Ballot() for k in range(276)}
    sample = []
    start = majority = scans = cleared = 0
    first = second = held = installed = restored = second_votes = None
    checks = []
    accepted = False
    for t,(row,entry) in enumerate(zip(rows,rec['trace'][j],strict=True),1):
        probe = arm!='Reset' and second and t<=second['scene']+4
        lead = max(bank,key=lambda k:bank[k].priority)
        rival = first['leader'] if probe else min((k for k in bank if k!=lead),key=lambda k:bank[k].age)
        top = bank[lead]
        state = [lead,top.votes(),not top.priority[0],int(majority>0)]
        assert entry==[[lead,rival],*state[1:]],(arm,j,t)
        sample.append(audit.score(state,row,j))
        y = row[24+j]
        if probe:
            a,b = audit.PAIRS[rival]
            vote = int(held.margin[2*row[a]+row[b]]>0)
            checks.append([t,vote,int(vote==y)])
        if sample[-1][0] and second is None:
            scans += 1
            legal = (min(top.costs)==0 and top.age>=32 and
                     all(top.hist[k,1]+top.hist[k,0]>0 for k in range(4)))
            if legal and (not first or lead!=first['leader']):
                event = dict(scene=t,leader=lead,seen=top.age)
                if first:
                    second = event
                    second_votes = top.votes()
                else:
                    first = event
                    if arm!='Reset':
                        held = deepcopy(top)
                if t<=1408:
                    start = t-1
                    cleared += 192
        majority += 2*y-1
        for k in ([lead] if probe else [lead,rival]):
            a,b = audit.PAIRS[k]
            bank[k].update(2*row[a]+row[b],y)
        if probe and len(checks)==4:
            accepted = sum(d[2] for d in checks)==4
            if arm=='Blind' or (accepted and arm in ('Addresses','Recall','Borrow')):
                ids = set(audit.PAIRS[first['leader']]+audit.PAIRS[second['leader']])
                candidates = ids|{v for k in bank for v in audit.PAIRS[k]}
                installed = sorted(sorted(candidates,key=lambda v:(v not in ids,v))[:4])
                bank = rebuild(bank,installed)
                result = held if arm in ('Blind','Recall') else Ballot()
                if arm=='Borrow':
                    # Teach a new audit ballot from scratch with the signs of
                    # the second rule and the first rule's exact pattern totals.
                    for h,bit in enumerate(second_votes):
                        for _ in range(held.hist[h,0]+held.hist[h,1]):
                            result.update(h,int(bit))
                    assert result.age==held.age and result.reserve==held.reserve
                    assert list(map(abs,result.margin))==list(map(abs,held.margin))
                    assert result.priority==held.priority
                restored = dict(counts=result.record(0)[1],seen=result.age,table=result.votes(),
                                reserve=result.reserve,demoted=not result.priority[0])
                bank[first['leader']] = result
        if t%128==0 and t!=1536:
            stage = rec['stages'][str(t)]
            check_state(bank,j,majority,stage['before'])
            if (j,start,t) not in cache:
                cache[j,start,t] = ranking(rows[start:t],j)
            scores = cache[j,start,t]
            assert scores==stage['scores'][j]
            decision = None if t==128 else rec['decisions'][str(t)][j]
            keep = relist(bank,scores['Adjusted'],'Support',decision)
            assert keep==stage['links'][j]
            bank = rebuild(bank,keep)
            assert len(bank)==stage['pairs']==6
            assert stage['sender_bins']==(0 if t==1408 else 192)
            check_state(bank,j,majority,stage['after'])
    check_state(bank,j,majority,rec['end'])
    expected = dict(first=first,second=second,checks=checks,accepted=accepted,installed=installed,restored=restored)
    assert expected==rec['events'][j]
    return sample,dict(scans=scans,cleared_bins=cleared,checks=len(checks),
                       installed=int(bool(installed)),copies=int(bool(first) and arm!='Reset'))


def assess(rec,stats,tests,live,layout,task,flags):
    switches = {'B-before':(rec['stages']['1024']['before']['leaders'],tests[1])}
    for t in (1024,1032,1056,1152,1280,1408,1536):
        if t==1536:
            leaders = rec['end']['leaders']
        elif t%128==0:
            leaders = rec['stages'][str(t)]['after']['leaders']
        else:
            leaders = [[h[t][0][0],*h[t][1:]] for h in rec['trace']]
        switches[str(t)] = leaders,tests[TASKS.index(task)]
    for k,batch in zip('ABC',tests,strict=True):
        switches[k] = rec['end']['leaders'],batch
    assert stats['frozen'].keys()==switches.keys()
    frozen = {}
    for k,(leaders,events) in switches.items():
        assert len(leaders)==8
        block = [audit.score(state,row,j) for j,state in enumerate(leaders) for row in events]
        audit.check_totals(stats['frozen'][k],block)
        frozen[k] = block
    for j,v in enumerate(stats['receivers']):
        table = rec['trace'][j][1024:]
        laws = [audit.PAIRS.index(tuple(sorted([layout[(j+h)%8],layout[(j+h+1)%8]]))) for h in range(3)]
        signs = ['1001' if x else '0110' for x in flags[j]]
        def exact(truth):
            return [i for i,(ids,vote,*_) in enumerate(table) if ids[0]==truth and vote==signs[laws.index(truth)]]
        key = laws[TASKS.index(task)]
        won = exact(key)
        last = rec['end']['leaders'][j][:2]==[key,signs[TASKS.index(task)]]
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
        assert v==expected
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
    rows,tests,layout = regenerate(seed,task,item)
    assert set(item['records'])==set(summary['stats'])==set(ARMS)
    counts,events,cache = Counter(),{},{}
    for arm in ARMS:
        rec,stats = item['records'][arm],summary['stats'][arm]
        assert len(rec['events'])==len(rec['trace'])==len(stats['receivers'])==8
        assert set(rec['stages'])==set(map(str,range(128,1536,128)))
        assert set(rec['decisions'])==set(map(str,range(256,1536,128)))
        budget = Counter(dict(calls=24576,counts=270336,sorts=88,peak=276))
        live = []
        for j in range(8):
            samples,cost = replay(rec,rows,j,arm,cache)
            live.append(samples)
            budget.update(cost)
        assert dict(budget)==rec['budget']
        events[arm],n = assess(rec,stats,tests,live,layout,task,item['signs'])
        counts.update(dict(live=12288,calls=24576,frozen=n,checks=budget['checks']))
    assert len(summary['comparisons'])==15
    for b,a in combinations(ARMS,2):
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
    for block,seeds in [('earlier',PAST),('fresh',EXTRA)]:
        def same(seed,task,j,a,b):
            case = evidence[f'{seed}-{task}']['records']
            left,right = case[a],case[b]
            return (left['trace'][j]==right['trace'][j] and
                    left['end']['digests'][j]==right['end']['digests'][j])
        def loss(task,arm,only=None):
            data = [cases[f'{seed}-{task}']['stats'][arm]['receivers'][j] for seed in seeds
                    for j in range(8) if only is None or (seed,j) in only]
            return (sum(q['errors'][1] for q in data),sum(q['errors'][3] for q in data),
                    sum(q['frozen']['1536'] for q in data),sum(q['exact'] for q in data))
        conflict = []
        memory = reuse = verdict = True
        for seed,j in product(seeds,range(8)):
            signs = evidence[f'{seed}-Return']['signs'][j]
            if signs[0]!=signs[1]:
                conflict.append((seed,j))
            else:
                memory &= all(same(seed,task,j,'Recall','Borrow') for task in TASKS)
            reuse &= same(seed,'Stay',j,'Reset','Recall')
            verdict &= same(seed,'Return',j,'Recall','Blind')
        activations = sum(evidence[f'{s}-Return']['records']['Recall']['events'][j]['installed'] is not None
                          for s,j in conflict)
        memory &= activations>0
        x,y,z,w = loss('Return','Recall',conflict)
        for a in ('Borrow','Addresses'):
            early,_,final,_ = loss('Return',a,conflict)
            memory &= x<early and z<=final
        x,y,z,w = loss('Return','Recall')
        for a in ('Reset','Probe'):
            early,late,_,exact = loss('Return',a)
            reuse &= x<early and y<late and w>=exact
        novel = loss('Novel','Recall')
        blind = loss('Novel','Blind')
        reuse &= y+novel[1]<loss('Return','Reset')[1]+loss('Novel','Reset')[1]
        verdict &= novel[1]<blind[1] and novel[2]<=blind[2]
        trials = [q for s in seeds for q in evidence[f'{s}-Novel']['records']['Recall']['events']
                  if len(q['checks'])==4]
        blocks[block] = dict(memory=memory,reuse=reuse,verdict=verdict,conflicts=activations,
            decisions=len(trials),false=sum(q['installed'] is not None for q in trials))
    attempts = sum(b['decisions'] for b in blocks.values())
    ok = attempts>0 and sum(b['false'] for b in blocks.values())<=attempts/8
    answer = dict(blocks=blocks,false_ok=ok)
    for field in ('memory','reuse','verdict'):
        answer[field] = blocks['earlier'][field] and blocks['fresh'][field]
    return answer


def anchors(folder,cases,evidence):
    for stem,digest in PINS.items():
        raw = (folder/(stem+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        archive = json.loads(raw)
        for seed,task in product(PAST,TASKS):
            name = f'{seed}-{task}'
            item = evidence[name]
            j, = [i for i,operators in enumerate(item['signs']) if not any(operators)]
            for arm in ('Reset','Addresses','Probe','Recall'):
                if stem=='summary':
                    previous = archive['cases'][name]['stats'][arm]['receivers'][j]
                    assert previous==cases[name]['stats'][arm]['receivers'][j]
                else:
                    ref = archive[name]
                    assert ref['test']==item['test'] and ref['layout']==item['layout']
                    for u,v in zip(ref['training'],item['training'],strict=True):
                        assert u[:24]==v[:24] and u[24+j]==v[24+j]
                    r = ref['records'][arm]
                    rec = item['records'][arm]
                    assert r['trace'][j]==rec['trace'][j]
                    assert r['end']['digests'][j]==rec['end']['digests'][j]
                    assert dict(r['events'][j],restored=rec['events'][j]['restored'])==rec['events'][j]
                    for t,stage in r['stages'].items():
                        current = rec['stages'][t]
                        assert stage['scores'][j]==current['scores'][j]
                        assert stage['links'][j]==current['links'][j]
    for seed,task,arm in product(PAST+EXTRA,TASKS,ARMS):
        for j in range(8):
            c = evidence[f'{seed}-{task}']['records']
            candidate = c[arm]
            shared = evidence[f'{seed}-Return']['records']['Reset']
            assert candidate['trace'][j][:1025]==shared['trace'][j][:1025]
            alarm = c['Reset']['events'][j]['second']
            t = alarm['scene'] if alarm else 1536
            assert candidate['trace'][j][:t]==c['Reset']['trace'][j][:t]
            if arm!='Reset':
                assert candidate['trace'][j][:t+4]==c['Probe']['trace'][j][:t+4]
                assert candidate['events'][j]['checks']==c['Probe']['events'][j]['checks']
            if arm in ('Addresses','Borrow'):
                assert candidate['events'][j]['installed']==c['Recall']['events'][j]['installed']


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
    assert all(set(v)==set(ARMS) and all(0<x<float('inf') for x in v.values()) for v in files['cpu.json'].values())
    anchors(args.base,cases,evidence)
    counts = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(trial,[(k,v,cases[k]) for k,v in evidence.items()]):
            counts.update(result)
    assert decision(cases,evidence)==report['decision']
    print('Verified C71, signs, all alarms, votes, costs, ranking, decisions, predictions and gates',dict(counts))
    print(report['decision'])


if __name__=='__main__':
    main()
