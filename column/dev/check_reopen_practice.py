"""C98 self-review. Regenerate the task and reconstruct each sender from error traces."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import check_second_check as c95
from check_second_check import N,PAIRS,Histogram,pattern,c89,forecasts,single

CASES = ('Stable','Single','Across','Opposite')
ARMS = ('Frozen','Readers','Relay')
SEEDS = c95.SEEDS
COUNT = 1280


def bits(row):
    return ''.join(map(str,row))


def state_bit(state,x):
    k,table,sign = state
    return int((table[pattern(x,k)]=='1')!=bool(sign))


def regenerate(seed,prior,old,archive,saved):
    source = c95.base_id(seed)
    top = single.prepare(source,prior)[8:]
    slots = prior['mapping']
    for j,q in enumerate(top):
        assert q[1]=='0110' and set(PAIRS[q[0]])=={slots[j],slots[(j+2)%8]}
    order,signs,initial,walks,tests = c95.c85.regenerate(seed,prior,archive,archive)
    assert (order,signs,initial)==(old['layout'],old['signs'],old['initial'])
    rings = [list(range(i,8,2)) for i in (0,1)]
    rings.sort(key=lambda r:min(slots[j] for j in r))
    practice = archive['walks']['4']['records']['Target']
    score = c95.inspect('Target',practice,walks['4'],tests,top,slots,initial,order,signs,rings,seed,'4')
    assert score['frozen']==old['stats']['4']['Target']['frozen'] and score['frozen']['exact']==8
    costs = old['stats']['4']['Target']['costs']
    assert all(costs[a]==n for a,n in score['costs'].items())
    start,gauge = [],[]
    for j,c in enumerate(score['cells']):
        b = c['blocks'][-1]
        assert b['exact'] and c['stop']
        v = [PAIRS.index(tuple(b['pair'])),b['table'],practice['rounds'][-1][j][1]]
        start.append(v)
        gauge.append(state_bit(v,[0]*24)^signs[j])
    assert all(gauge[j]==gauge[j-2] for j in N)
    rng = Random('reopen-'+seed)
    change = rng.randrange(2,130)
    first = rng.choice(list(N))
    outside = rng.sample(order[8:],k=2)
    selected = [rng.randrange(2),rng.randrange(2)]
    fresh = [rng.randrange(2),rng.randrange(2)]
    tasks = {}
    for key,hops in zip(CASES,[[],[0],[0,3],[0,4]],strict=True):
        targets = [(first+h)%8 for h in hops]
        mapping = [[order[i],order[(i+1)%8]] for i in N]
        truth = list(signs)
        for h,j in enumerate(targets):
            mapping[j][selected[h]]=outside[h]
            truth[j]=fresh[h]
        affected = [i for i in N if i in targets or (i+2)%8 in targets]
        assert len(affected)==len(hops)*2
        tasks[key] = dict(changed=targets,pairs=list(map(sorted,mapping)),signs=truth,affected=affected)
    forbidden = {v[:24] for v in prior['lower']+archive['stream']+archive['probes']}
    forbidden.update(v[p:p+24] for block in prior['sources'].values() for v in block for p in [0,24])
    forbidden.update(bits(u[0]) for walk in walks.values() for u in walk)
    assert len(saved['rows'])==1792
    x = walks['4'][-1][0]
    rows = []
    for i,value in enumerate(saved['rows']):
        if i<COUNT:
            changes = set(rng.sample(list(range(24)),4))
            x = [int(bool(v)!=(j in changes)) for j,v in enumerate(x)]
        else:
            x = [rng.randrange(2) for _ in range(24)]
            while bits(x) in forbidden:
                x = [rng.randrange(2) for _ in range(24)]
        noise = [rng.randrange(2) for _ in range(16)]
        assert bits(x+noise)==value
        forbidden.add(bits(x))
        rows.append((x,noise))
    return dict(switch=change,start=start,top=top,mapping=slots,base=int(source),gauge=gauge,
                cases=tasks,prior=costs),rows


def data(rows,spec,key):
    task=spec['cases'][key]
    for i,(x,h) in enumerate(rows):
        current = task if i+1>=spec['switch'] else spec['cases']['Stable']
        target = [(x[a]+x[b]+c)%2 for (a,b),c in zip(current['pairs'],current['signs'],strict=True)]
        yield x,h,target,[int(target[j]!=target[(j+2)%8]) for j in N]


def classify(state,task,gauge,j):
    if list(PAIRS[state[0]])!=task['pairs'][j] or '.' in state[1]:
        return -1
    matches = [int(state[1][p])^state[2]^(p//2)^(p%2)^task['signs'][j]^gauge[j] for p in range(4)]
    return matches[0] if len(set(matches))==1 else -1


def verify_sender(j,arm,rec,spec,task,rows,live,counts,moves):
    """Only adjacent reader reports can nominate this sender. Validate reports separately."""
    log = rec['logs'][j]
    initial = spec['start'][j]
    state = initial
    bank = None
    cursor = 0
    events = []
    def lead():
        return max(bank,key=lambda k:(bank[k].rank,-k))
    def snapshot(k):
        h = bank[k]
        return [k,h.vote,not h.rank[0],0]
    def digest():
        payload = [bank[k].entry(k) for k in sorted(bank)]
        return sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest()
    for t,(x,_,y,z) in enumerate(rows[:COUNT],1):
        guess = state_bit(state,x)
        live[t-1].append(guess)
        if bank is None:
            alarms = rec['reports'][t-1]
            local = alarms[j]==alarms[j-2]=='0'
            if arm=='Frozen' or not local or arm=='Relay' and alarms[j-4]+alarms[j-6]!='11':
                continue
            h = log[cursor]
            cursor += 1
            anchor = int(not guess)
            opened = list(PAIRS[state[0]])
            while len(opened)<4:
                opened.append(min(set(range(24))-set(opened)))
            assert h['wake']==t and h['initial']==sorted(opened) and h['anchor']==anchor
            moves[t,j] = 1
            seed = x
            bank = {PAIRS.index(v):Histogram(PAIRS.index(v),seed) for v in combinations(sorted(opened),2)}
            counts['created']+=6
            hint = None
            start = t
            events.append(dict(wake=t,stop=None,attempts=0,anchor_error=bool(anchor^y[j]^spec['gauge'][j]),
                               false=t<spec['switch'] or j not in task['changed'],result=None))
        else:
            age = t-start
            counts['active']+=1
            events[-1]['attempts']+=1
            choice = lead()
            unbiased = min((q.age,k) for k,q in bank.items() if k!=choice)[1]
            second = unbiased if hint is None or hint==choice else hint
            delta = [z[l]^rows[t-2][3][l] for l in (j,j-2)]
            use = delta[0]==delta[1]
            bit = int(sum(delta)==2)
            assert h['trace'][age-1]==[[[choice,second],*snapshot(choice)[1:]],unbiased,bit,int(use)]
            if use:
                for k in (choice,second):
                    bank[k].append(pattern(rows[t-2][0],k),pattern(x,k),bit)
                    counts['updates']+=1
            if age%128==0:
                b = h['blocks'][age//128-1]
                counts['readiness']+=1
                rank = [0]*24
                for m in range(start,t):
                    prior,cur = rows[m-1],rows[m]
                    if all(prior[3][l]!=cur[3][l] for l in (j,j-2)):
                        for loc in range(24):
                            rank[loc]+=int(cur[0][loc]!=prior[0][loc])
                order = sorted(range(24),key=lambda loc:(-rank[loc],loc))
                k = PAIRS.index(tuple(sorted(order[:2])))
                leader = lead()
                assert b['state']==snapshot(leader) and b['digest']==digest()
                if k in bank:
                    gate = c89.criterion(bank[k],c95.changed(bank[k]),k,rank)
                    assert gate.pop('matches')
                    gate.update(present=True,seen=bank[k].age,state=snapshot(k))
                    counts['fits']+=1
                else:
                    gate = dict(top=order[:3],lead=rank[order[1]]-rank[order[2]],present=False,ready=False)
                assert gate==b['candidate']
                if gate['ready']:
                    assert b['revision'] is None and b['next'] is None
                    state = [k,bank[k].vote,anchor]
                    assert h['stop']==t and h['state']==state
                    assert len(h['trace'])==age and len(h['blocks'])==age//128
                    events[-1].update(stop=t,result=classify(state,task,spec['gauge'],j))
                    moves[t,j] = -1
                    bank = None
                    continue
                counts['sorts']+=1
                rv = b['revision']
                incumbent = bank[leader]
                protected = set(PAIRS[leader]) if age>=256 and incumbent.safe else set()
                check = None if age==128 else dict(seen=incumbent.age,errors=incumbent.minimum,
                              supported=incumbent.safe,reserved=bool(protected),override=bool(protected-set(order[:4])))
                new = sorted(sorted(order,key=lambda loc:loc not in protected)[:4])
                assert rv['links']==new and rv['decision']==check and rv['scores']==dict(cochanges=rank)
                keys = [PAIRS.index(v) for v in combinations(new,2)]
                counts['created']+=len(set(keys)-set(bank))
                bank = {i:bank[i] if i in bank else Histogram(i,seed) for i in keys}
                hint = k if gate['lead']>=4 else None
                counts['assigned']+=hint is not None
                assert rv['digest']==digest() and hint==b['next']
        state = [lead(),bank[lead()].vote,anchor]
    assert len(log)==cursor and rec['end'][j]==state
    if bank is not None:
        assert h['state'] is None and h['stop'] is None
        assert len(h['trace'])==COUNT-start and len(h['blocks'])==(COUNT-start)//128
    p = list(PAIRS[state[0]])
    return dict(events=events,trained=bool(events and not bank),untouched=state==initial,pair=p,
                identity=p==task['pairs'][j],correct=classify(state,task,spec['gauge'],j)==0)


def evaluate(states,spec,task,probes,saved):
    slots = [spec['mapping'].index(i) for i in range(24)]
    g = spec['gauge']
    signs = [classify(s,task,g,j) for j,s in enumerate(states)]
    paths = sum(v>=0 and v==signs[j-2] for j,v in enumerate(signs))
    exact = sum(max(sum(signs[j]==v for j in range(i,8,2)) for v in (0,1)) for i in (0,1))
    up = [0]*8
    down = [0]*8
    for (x,h,y,z),pair in zip(probes,saved,strict=True):
        sent = [state_bit(s,x) for s in states]
        output = forecasts(spec['top'],[(sent+h)[i] for i in slots])
        assert list(map(int,pair))==sent+output
        for j in N:
            up[j]+=int(z[j]!=output[j])
            down[j]+=int(y[j]!=sent[j])
    lower = [512-n if g[j] else n for j,n in enumerate(down)]
    aligned = sum(min(sum(down[b::2]),2048-sum(down[b::2])) for b in [0,1])
    old = spec['cases']['Stable']
    matching = different = 0
    for j in task['affected']:
        target, = [q for q in [j,(j+2)%8] if q in task['changed']]
        if old['signs'][target]!=task['signs'][target]:
            different+=up[j]
        else:
            matching+=up[j]
    return dict(upper=up,lower=lower,literal=sum(down),adjusted=aligned,status=signs,exact=exact,paths=paths,
               test=matching+different,collateral=sum(up)-matching-different,signs=dict(same=matching,flipped=different))


def verify_case(arm,rec,spec,task,rows):
    assert len(rows)==1792 and len(rec['end'])==len(rec['logs'])==8
    assert all(len(rec[k])==COUNT for k in ['reports','upper','sent'])
    live=[[] for _ in range(COUNT)]
    moves={}
    counts = Counter()
    cells = [verify_sender(j,arm,rec,spec,task,rows,live,counts,moves) for j in N]
    used = peak = 0
    for key in sorted(moves):
        used += 6*moves[key]
        peak=max(peak,used)
    slots = [spec['mapping'].index(i) for i in range(24)]
    losses = set()
    blocks = [0]*10
    for i,(_,noise,_,target) in enumerate(rows[:COUNT]):
        output = forecasts(spec['top'],[(live[i]+noise)[v] for v in slots])
        correct = [int(u==v) for u,v in zip(output,target,strict=True)]
        assert rec['sent'][i]==bits(live[i]) and rec['upper'][i]==bits(output) and rec['reports'][i]==bits(correct)
        losses.update((i+1,j) for j in N if not correct[j])
        blocks[i//128]+=correct.count(0)
    prior = {(t,j) for t,j in losses if t<spec['switch']}
    failed = {(t,j) for t,j in losses-prior if j in task['affected']}
    a,b=counts['active'],counts['updates']
    costs=dict(active=a,lower=2*a,updates=b,frozen=10240-a,upper=10240,scores=a*24,functions=b*5,
         previous=b,readiness=counts['readiness'],fits=counts['fits'],sorts=counts['sorts'],
         assigned=counts['assigned'],created=counts['created'],peak=peak,reports=10240,
         returns=0 if arm=='Frozen' else 20480,relay=20480 if arm=='Relay' else 0,changes=2*a)
    assert rec['costs']==costs
    test = evaluate(rec['end'],spec,task,rows[COUNT:],rec['probe'])
    summary = dict(cells=cells,test=test,blocks=blocks,costs=costs,before=len(prior),live=len(failed),
                  late=sum(t>1024 for t,_ in failed),outside=len(losses-prior-failed))
    if arm=='Relay':
        same = []
        for old,(k,v,r) in zip(spec['start'],rec['end'],strict=True):
            same.append([k,v,int((v[0]=='1')!=bool(state_bit(old,[0]*24)))])
        summary['carry'] = evaluate(same,spec,task,rows[COUNT:],rec['carry'])
    return summary


def verify(seed,prior,old,archive,saved,layout,timings):
    spec,rows = regenerate(seed,prior,old,archive,saved)
    assert set(timings)==set(saved['cases'])==set(CASES)
    metrics = {}
    totals = Counter()
    for key in CASES:
        task = spec['cases'][key]
        records = saved['cases'][key]
        batch = list(data(rows,spec,key))
        metrics[key] = {}
        assert set(records)==set(timings[key])==set(ARMS)
        for arm in ARMS:
            rec = records[arm]
            r = verify_case(arm,rec,spec,task,batch)
            metrics[key][arm]=r
            assert r==layout['metrics'][key][arm]
            if key=='Stable':
                assert not any(r['blocks']) and not any(rec['logs'])
            cpu = timings[key][arm]
            ticks = {q['wake'] for events in rec['logs'] for q in events}|set(range(128,1281,128))
            assert sorted(ticks)==[n for n,size in cpu['bytes'] if size>0] and 0<cpu['seconds']<float('inf')
            totals.update(r['costs'])
            totals['probes']+=8192*(1+(arm=='Relay'))
    assert layout==dict(spec,metrics=metrics)
    return totals


def decide(layouts):
    result={}
    for name,seeds in [('earlier',SEEDS[:12]),('later',SEEDS[12:])]:
        stable = all(sum(m['blocks'])==0 and m['costs']['lower']==0 and m['test']['exact']==8 and
                     all(v['untouched'] and len(v['events'])==0 for v in m['cells'])
                     for seed in seeds for m in layouts[seed]['metrics']['Stable'].values())
        gates={}
        for key in CASES[1:]:
            n = len(seeds)*(1 if key=='Single' else 2)
            held = True
            totals = Counter()
            for seed in seeds:
                row = layouts[seed]
                task = row['cases'][key]
                m = row['metrics'][key]
                q = m['Relay']
                for j,c in enumerate(q['cells']):
                    if j in task['changed']:
                        held &= bool(c['events'])
                        totals['solved']+=c['correct'] and c['trained']
                    else:
                        held &= c['untouched']
                for method in ('Readers','Relay'):
                    h = m[method]
                    totals[method]+=sum(e['false'] for c in h['cells'] for e in c['events'])
                held &= (q['outside']==q['test']['collateral']==q['before']==0)
                totals.update(test=q['test']['test'],late=q['late'],live=q['live'],frozen=m['Frozen']['live'],
                    work=m['Readers']['costs']['active']-q['costs']['active'],reader=m['Readers']['live'],
                    other=m['Readers']['test']['test'])
                for kind in ('flipped','same'):
                    totals[kind]+=q['carry']['signs'][kind]-q['test']['signs'][kind]
            good = all([stable,held,totals['Relay']==0,n-totals['solved']<=n//10,totals['test']<=1024*n//20,
                    totals['late']<=512*n//20,totals['frozen']>0,totals['live']<=totals['frozen']//2])
            cost = (totals['Readers']>totals['Relay'] and totals['work']>0
                    and totals['reader']>=totals['live'] and totals['other']>=totals['test'])
            gates[key] = dict(recovery=good,exchange=cost,sign=totals['flipped']>0 and totals['same']>=0)
        result[name]=dict(stable=stable,gates=gates)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    for key in ('base','prior','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    starts=single.anchors(args.base)
    known={}
    for key,pin in [('summary','92dadeb94675b43ed0d8814c1a26849504ddfb1926b2ad94ed1a2a8263c4e865'),
                    ('evidence','e8456efc2d4bef29f72cfd4ed2a27bdd6005d2d416f367a3e09169a8faf9cae4')]:
        body=(args.prior/(key+'.json')).read_bytes()
        assert sha256(body).hexdigest()==pin
        known[key]=json.loads(body)
    result={}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        assert name in ('summary.json','comparison.html','resources.json','evidence.json') and name not in result
        body=(args.out/name).read_bytes()
        assert sha256(body).hexdigest()==digest
        result[name]=json.loads(body) if name.endswith('.json') else body.decode()
    summary=result['summary.json']
    assert summary==json.JSONDecoder().raw_decode(result['comparison.html'].split('const DATA=',1)[1])[0]
    evidence,cpu = result['evidence.json'],result['resources.json']
    assert set(evidence)==set(cpu)==set(summary['layouts'])==set(SEEDS)
    show = json.JSONDecoder().raw_decode(result['comparison.html'].split('const REPORTS=',1)[1])[0]
    assert show=={s:{k:{a:''.join(evidence[s]['cases'][k][a]['reports']) for a in ARMS} for k in CASES} for s in SEEDS}
    totals=Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs=[pool.submit(verify,s,starts[c95.base_id(s)],known['summary']['layouts'][s],known['evidence'][s],
            evidence[s],summary['layouts'][s],cpu[s]) for s in SEEDS]
        for s,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(s,'verified',flush=True)
    assert summary['decision']==decide(summary['layouts'])
    print('Verified C95 starts, streams, local alarms and anchors, every update and forecast, coverage, budgets, decisions, hashes and viewer data',dict(totals))


if __name__=='__main__':
    main()
