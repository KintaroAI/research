"""C84 self-review by direct edge labels, shortest paths and signed-margin histories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_reader_feedback as single
from check_reader_feedback import prior,check,forecasts,N
from check_local_readiness import prev

SEEDS = ('8401','8402','8403','8404')
ARMS = ('Ordinary','Shuffled','Change')


def regenerate(seed,item,saved):
    source = Random('walk-'+seed)
    order = source.sample(range(24),k=24)
    signs = [source.randrange(2) for j in N]
    initial = [sorted(source.sample(range(24),k=4)) for j in N]
    past = {tuple(map(int,r[:24])) for r in item['lower']}
    past.update(tuple(map(int,v[i:i+24])) for batch in item['sources'].values()
                for v in batch for i in (0,24))
    assert len(saved)==2048
    rows = []
    for i,row in enumerate(saved):
        if 0<i<1024:
            k = source.randrange(24)
            x = tuple(u^int(t==k) for t,u in enumerate(rows[-1][0]))
        else:
            x = tuple(source.randrange(2) for _ in range(24))
            while i>0 and x in past:
                x = tuple(source.randrange(2) for _ in range(24))
        past.add(x)
        extra = [source.randrange(2) for _ in range(16)]
        assert list(map(int,row))==list(x)+extra
        def truth(j,n):
            raw = sum(x[order[(j+h)%8]] for h in range(n))
            return (raw+signs[j]+(signs[(j+2)%8] if n==4 else 0))%2
        rows.append((list(x),extra,[truth(j,2) for j in N],[truth(j,4) for j in N]))
    perm = list(range(1,1024))
    source.shuffle(perm)
    return order,signs,initial,[0]+perm,rows


def rounds(mapping,low):
    # A root r steps away can transmit its initial-message difference in r rounds.
    history = []
    for distance in (0,1,2):
        packets = []
        for j in N:
            options = {(j+2*d)%8 for d in range(-distance,distance+1)}
            root = min(options,key=mapping.__getitem__)
            packets.append([mapping[root],int(low[root]!=low[j])])
        history.append(packets)
    return history


def replay(log,initial,rows,use_ordinary):
    bank = {k:prev.Ballot() for k in check.bank_ids(initial)}
    majority = 0
    created = 6
    def state():
        k = max(bank,key=lambda h:bank[h].priority)
        c = bank[k]
        return [k,c.votes(),not c.priority[0],int(majority>0)]
    assert len(log['trace'])==len(rows)==1024 and len(log['blocks'])==8
    for i,(entry,r) in enumerate(zip(log['trace'],rows,strict=True),1):
        leader,*rest = state()
        second = min((k for k in bank if k!=leader),key=lambda k:bank[k].age)
        assert entry==[[leader,second],*rest]
        majority += 2*r[-1]-1
        for k in (leader,second):
            a,b = check.PAIRS[k]
            bank[k].update(2*r[a]+r[b],r[-1])
        if i%128:
            continue
        q = log['blocks'][i//128-1]
        c = bank[state()[0]]
        assert q['state']==state() and q['digest']==prior.digest(bank) and q['seen']==c.age
        consistent = all(c.margin) and sum(map(abs,c.margin))==c.age
        legal = tuple(int(m>0) for m in c.margin) in prev.audit.RULES
        assert q['ready']==(consistent and legal and c.age>=32)
        revision = q['revision']
        if i==1024:
            assert revision is None
            continue
        if use_ordinary:
            scores = prev.ranking(rows[:i],0)
            rank = scores['Adjusted']
        else:
            steps = [n for n in range(1,i) if rows[n][-1]!=rows[n-1][-1]]
            rank = [sum(rows[n][h]!=rows[n-1][h] for n in steps) for h in range(24)]
            scores = dict(cochanges=rank)
        assert scores==revision['scores'] and (revision['decision'] is None)==(i==128)
        links = prev.relist(bank,rank,'Support',revision['decision'])
        assert links==revision['links']
        ids = check.bank_ids(links)
        created += len(set(ids)-bank.keys())
        bank = {k:bank[k] if k in bank else prev.Ballot() for k in ids}
        assert revision['digest']==prior.digest(bank)
    return state(),created


def polarity(state,order,signs,j):
    pair,table = state[:2]
    if set(check.PAIRS[pair])!={order[j],order[(j+1)%8]}:
        return None
    for bit in (0,1):
        if all(table[2*a+b]==str((a+b+bit+signs[j])%2) for a in (0,1) for b in (0,1)):
            return bit
    return None


def test_scores(rows,final,top,mapping,signs,order,rings,offsets,record):
    inverse = [mapping.index(i) for i in range(24)]
    def outputs(messages,noise):
        return forecasts(top,[(messages+noise)[i] for i in inverse])
    def send(x):
        return [int(a!=b) for a,b in zip(offsets,forecasts(final,x),strict=True)]
    literal = [0]*8
    high = [0]*8
    counts = Counter()
    assert set(record)=={'normal','swap','noise'} and all(len(batch)==512 for batch in record.values())
    for i,((x,z,y,upper),(dx,dz,_,target)) in enumerate(zip(rows[:512],rows[512:],strict=True)):
        msg = send(x)
        a,b,c = outputs(msg,z),outputs(send(dx),z),outputs(msg,dz)
        for key,values in zip(('normal','swap','noise'),(a,b,c),strict=True):
            assert values==list(map(int,record[key][i]))
        for j in N:
            literal[j] += msg[j]!=y[j]
            high[j] += a[j]!=upper[j]
            conflict = upper[j]!=target[j]
            counts.update(conflicts=int(conflict),joint=int(conflict and a[j]==upper[j] and b[j]==target[j]),
                original=int(conflict and a[j]==upper[j]),donor=int(conflict and b[j]==target[j]),
                flips=int(conflict and a[j]!=b[j]),same_flips=int(not conflict and a[j]!=b[j]),
                all_donor=int(b[j]==target[j]),noise_flips=int(a[j]!=c[j]))
    orient = []
    for j,q in enumerate(final):
        delta = polarity(q,order,signs,j)
        orient.append(None if delta is None else int(delta!=offsets[j]))
    paths = [orient[j] in (0,1) and orient[j]==orient[(j+2)%8] for j in N]
    result = []
    for cycle in rings:
        a = sum(literal[j] for j in cycle)
        o = [orient[j] for j in cycle]
        result.append(dict(exact=[o.count(0),o.count(1)],errors=[a,2048-a]))
    return dict(polarity=orient,counts=result,paths=paths,literal=sum(literal),
                exact=sum(max(k['exact']) for k in result),lower=sum(min(k['errors']) for k in result),
                test=sum(high),upper=high,swaps=dict(counts))


def inspect(rec,practice,tests,top,mapping,initial,order,signs,rings,ordinary):
    inverse = [mapping.index(i) for i in range(24)]
    assert len(rec['logs'])==8
    assert all(len(rec[k])==1024 for k in ('sent','upper','reports','broadcast','relative'))
    first = practice[0][2]
    messages = rounds(mapping,first)
    assert rec['rounds']==messages
    inferred = [0]*8
    blocks = [0]*8
    traces = [[] for _ in N]
    counters = [Counter(toggles=0,targets=0,ties=0,errors=0) for _ in N]
    for i,(x,noise,y,z) in enumerate(practice):
        current = []
        for j,log in enumerate(rec['logs']):
            pairs,*terms = log['trace'][i]
            current.append([pairs[0],*terms])
        sent = forecasts(current,x)
        upper = forecasts(top,[(sent+noise)[p] for p in inverse])
        assert sent==list(map(int,rec['sent'][i])) and upper==list(map(int,rec['upper'][i]))
        reported = [a==b for a,b in zip(upper,z,strict=True)]
        assert reported==list(map(int,rec['reports'][i]))
        blocks[i//128] += reported.count(False)
        payload = [z[j]^practice[i-1][3][j] for j in N] if i else z
        assert payload==list(map(int,rec['broadcast'][i]))
        for j in N:
            if i:
                changed = payload[j]+payload[(j-2)%8]==2
                counters[j]['toggles'] += changed!=(practice[i-1][2][j]!=y[j])
                inferred[j] ^= int(changed)
            real = first[j]^y[j]
            counters[j].update(targets=int(real!=inferred[j]),errors=int(real!=sent[j]),
                               ties=prev.audit.score(current[j],x+[real],0)[1])
            traces[j].append(x+[inferred[j]])
        assert inferred==list(map(int,rec['relative'][i]))
    cells,final = [],[]
    created = 0
    for j,log in enumerate(rec['logs']):
        state,amount = replay(log,initial[j],traces[j],ordinary)
        final.append(state)
        created += amount
        history = []
        for q in log['blocks']:
            state = q['state']
            history.append(dict(pair=list(check.PAIRS[state[0]]),table=state[1],seen=q['seen'],ready=q['ready'],
                                exact=polarity(state,order,signs,j)==first[j]))
        declared = [t for t,b in enumerate(history) if b['ready']]
        when = 128*(declared[0]+1) if declared else None
        stable = None
        for t in range(7,-1,-1):
            if not history[t]['ready'] or not history[t]['exact']:
                break
            stable = 128*(t+1)
        cells.append(dict(counters[j],blocks=history,first=when,
            false=bool(declared and not history[declared[0]]['exact']),stable=stable,
            false_checks=sum(not history[t]['exact'] for t in declared)))
    costs = dict(lower=16384,upper=8192,observations=196608,sorts=56,readiness=64,support=48,
                 peak=48,created=created,reports=8192,broadcasts=16384,packets=32,packet_bits=192,closure=16)
    assert rec['costs']==costs
    scores = {}
    for key,values in [('before',messages[0]),('after',messages[-1])]:
        scores[key] = test_scores(tests,final,top,mapping,signs,order,rings,
                                  [d[1] for d in values],rec['swaps'][key])
    return dict(cells=cells,blocks=blocks,first=first,rounds=messages,costs=costs,**scores)


def verify(seed,archive,item,saved,times):
    start = str(int(seed)-400)
    top = single.prepare(start,archive)[8:]
    mapping = archive['mapping']
    for j,state in enumerate(top):
        assert state[1]=='0110' and set(check.PAIRS[state[0]])=={mapping[j],mapping[(j+2)%8]}
    order,signs,initial,perm,rows = regenerate(seed,archive,saved['stream'])
    rings = [list(range(h,8,2)) for h in (0,1)]
    rings.sort(key=lambda r:min(mapping[j] for j in r))
    assert set(times)==set(saved['records'])==set(ARMS)
    stats = {}
    for arm in ARMS:
        assert 0<times[arm]<float('inf')
        inputs = [rows[n] for n in perm] if arm=='Shuffled' else rows[:1024]
        stats[arm] = inspect(saved['records'][arm],inputs,rows[1024:],top,mapping,initial,order,signs,
                             rings,arm=='Ordinary')
    assert item==dict(layout=order,signs=signs,initial=initial,shuffle=perm,base=int(start),
                      prior=archive['records']['Ready']['costs'],mapping=mapping,top=top,components=rings,stats=stats)
    return Counter(upper_reports=24576,checks=49152,deliveries=49152,packets=96,closure=48,probes=98304)


def report(layouts):
    checks = {}
    required = False
    for seed,v in layouts.items():
        a,s,c = (v['stats'][m] for m in ARMS)
        final = c['after']
        swap = final['swaps']
        success = all([sum(q['toggles']+q['targets'] for q in c['cells'])==0,final['exact']>=7,
            final['paths'].count(False)<=2,final['lower']<=409,final['test']<=409,
            swap['conflicts']>=1800,swap['joint']>=swap['conflicts']-swap['conflicts']//5,
            swap['noise_flips']<=409])
        required |= any(p[1] for p in c['rounds'][-1])
        delta = sum(int(q['blocks'][1]['exact'])-int(u['blocks'][1]['exact'])
                    for q,u in zip(c['cells'],a['cells'],strict=True))
        order = sum(q['targets'] for q in s['cells'])>sum(q['targets'] for q in c['cells'])
        checks[seed] = dict(success=success,sign_gain=c['before']['test']-final['test'],speed=delta,
                            final=a['after']['test']-final['test'],order=order and s['after']['test']>final['test'])
    def at_least(k,n):
        return all(g[k]>=0 for g in checks.values()) and sum(g[k]!=0 for g in checks.values())>=n
    return dict(checks=checks,passed=all(g['success'] for g in checks.values()),
                signs=at_least('sign_gain',1) if required else None,order=all(g['order'] for g in checks.values()),
                speed=at_least('speed',3),final=at_least('final',3))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    prior_data = single.anchors(args.base)
    results = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        assert name in ('summary.json','evidence.json','resources.json','comparison.html') and name not in results
        blob = (args.out/name).read_bytes()
        assert sha256(blob).hexdigest()==digest
        results[name] = json.loads(blob) if name.endswith('.json') else blob.decode()
    logs,summary,cpu = [results[k+'.json'] for k in ('evidence','summary','resources')]
    assert summary==json.JSONDecoder().raw_decode(results['comparison.html'].split('const DATA=',1)[1])[0]
    layouts = summary['layouts']
    assert set(layouts)==set(logs)==set(cpu)==set(SEEDS)
    totals = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(verify,s,prior_data[str(int(s)-400)],layouts[s],logs[s],cpu[s]) for s in SEEDS]
        for seed,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(seed,'verified',flush=True)
    assert report(layouts)==summary['decision']
    print('Verified C80, walk, shuffles, change inference, offsets, readiness, votes, swaps, gates and viewer',
          dict(totals))


if __name__=='__main__':
    main()
