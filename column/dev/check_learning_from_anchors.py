"""C83 self-review. Reconstruct starts, teaching reports and eligibility with signed histograms."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_reader_feedback as single
from check_reader_feedback import prior,check,forecasts,N

SEEDS = ('8301','8302','8303','8304')


def regenerate(seed,original,stream):
    rng = Random('anchors-'+seed)
    order = rng.sample(range(24),k=24)
    initial = [sorted(rng.sample(range(24),k=4)) for i in N]
    known = {tuple(map(int,s[:24])) for s in original['lower']}
    known.update(tuple(map(int,s[k:k+24])) for batch in original['sources'].values()
                 for s in batch for k in (0,24))
    rows = []
    assert len(stream)==3072
    for line in stream:
        raw = tuple(rng.randrange(2) for _ in range(24))
        while raw in known:
            raw = tuple(rng.randrange(2) for _ in range(24))
        known.add(raw)
        z = [rng.randrange(2) for _ in range(16)]
        assert list(map(int,line))==list(raw)+z
        def truth(width):
            return [sum(raw[order[(j+h)%8]] for h in range(width))%2 for j in N]
        rows.append((list(raw),truth(2),truth(4),z))
    return order,initial,rows


def plan(mapping):
    # Verify the learned graph against its known two four-cycles before using this layout.
    rings = [sorted(range(i,8,2),key=lambda j:mapping[j]) for i in (0,1)]
    rings.sort(key=lambda r:mapping[r[0]])
    a,b = rings
    result = dict(Direct=list(N),Split1=[a[0],b[0]],Split2=[a[1],b[1]],
                  Together1=a[:2],Together2=b[:2])
    result.update(Early1=result['Split1'],Early2=result['Split2'])
    return rings,result


def teacher(k,stops,i,anchors,early):
    if k in anchors:
        return 'd'
    incoming = {(k-2)%8:stops[(k-2)%8],k:stops[(k+2)%8]}
    trusted = sorted(z for z,t in incoming.items() if t is not None and t<=i)
    if trusted:
        return str(trusted[0])
    return str(min(incoming)) if early else None


def probe(states,top,mapping,swaps,rows):
    inverse = [mapping.index(k) for k in range(24)]
    def high(sent,noise):
        return forecasts(top,[(sent+noise)[h] for h in inverse])
    counts = Counter()
    low = [0]*8
    upper = [0]*8
    assert set(swaps)=={'normal','noise','swap'} and all(len(v)==512 for v in swaps.values())
    for i,((x,y,z,noise),(other,_,target,padding)) in enumerate(zip(rows[2048:2560],rows[2560:],strict=True)):
        msg = forecasts(states,x)
        donor = forecasts(states,other)
        outputs = dict(normal=high(msg,noise),swap=high(donor,noise),noise=high(msg,padding))
        for method,answers in outputs.items():
            assert answers==list(map(int,swaps[method][i]))
        for k in N:
            a,b,h = (outputs[method][k] for method in ('normal','swap','noise'))
            u,v = z[k],target[k]
            low[k] += msg[k]!=y[k]
            upper[k] += a!=u
            counts.update(conflicts=int(u!=v),joint=int(u!=v and a==u and b==v),
                original=int(u!=v and a==u),donor=int(u!=v and b==v),all_donor=int(b==v),
                flips=int(u!=v and a!=b),same_flips=int(u==v and a!=b),noise_flips=int(a!=h))
    return low,upper,dict(counts)


def inspect(record,rows,layout,initial,top,mapping,anchors,early):
    logs = record['logs']
    assert len(logs)==8 and len(record['outputs'])==len(record['messages'])==2048
    stops = [log['stop'] for log in logs]
    starts = [log['start'] for log in logs]
    for j,o in enumerate(logs):
        clock = next((i for i in range(0,2048,128)
                      if teacher(j,stops,i,anchors,early) is not None),None)
        assert starts[j]==clock
        end = stops[j] or 2048
        span = end-clock if clock is not None else 0
        assert span==len(o['trace'])==len(o['reports'])==len(o['teachers'])
        assert stops[j] is None or span>=128
        release = next((clock+128*h for h,b in enumerate(o['blocks'],1) if b['ready']),None)
        assert stops[j]==release
    empty = [[check.PAIRS.index(tuple(slots[:2])),'....',False,0] for slots in initial]
    final = [log['blocks'][-1]['state'] if log['blocks'] else empty[j] for j,log in enumerate(logs)]
    teaching = [[] for _ in N]
    live = [0]*8
    blocks = [0]*16
    wrong = [0]*8
    direct = requests = reads = peak = 0
    inverse = [mapping.index(i) for i in range(24)]
    for i,(x,y,z,extra) in enumerate(rows[:2048]):
        current = empty.copy()
        active = {}
        for j in N:
            if stops[j] and stops[j]<=i:
                current[j] = final[j]
                reads += 1
                continue
            source = teacher(j,stops,i,anchors,early)
            if source is None:
                continue
            active[j] = source
            ids,*terms = logs[j]['trace'][i-starts[j]]
            current[j] = [ids[0],*terms]
        sent = forecasts(current,x)
        upper = forecasts(top,[(sent+extra)[k] for k in inverse])
        assert sent==list(map(int,record['messages'][i]))
        assert upper==list(map(int,record['outputs'][i]))
        for j in N:
            live[j] += sent[j]!=y[j]
            blocks[i//128] += upper[j]!=z[j]
        peak = max(peak,6*len(active))
        requests += len(set(active.values())-{'d'})
        for j,source in active.items():
            if source=='d':
                direct += 1
                good = sent[j]==y[j]
            else:
                k = int(source)
                good = upper[k]==z[k]
            q = sent[j] if good else 1-sent[j]
            assert logs[j]['teachers'][i-starts[j]]==source
            assert int(logs[j]['reports'][i-starts[j]])==good
            teaching[j].append(x+[q])
            wrong[j] += q!=y[j]
    n = sum(map(len,teaching))
    costs = Counter(active=n,checks=n*2,upper=16384,frozen=reads,direct=direct,queried=requests,
                   deliveries=n-direct,announced=2*sum(bool(t) for t in stops),external=direct+requests,
                   senders=24*n,peak=peak,created=0,readiness=0,sorts=0,support=0)
    lower,high,swaps = probe(final,top,mapping,record['swaps'],rows)
    cells = []
    for j,o in enumerate(logs):
        _,history,count = prior.replay(o,teaching[j],initial[j],0,True)
        assert history[-1]==final[j]
        costs.update(count)
        q = history[-1]
        a,b = check.PAIRS[q[0]]
        valid = q[1]=='0110' and {a,b}=={layout[j],layout[(j+1)%8]}
        sequence = o['teachers'][::128]
        assert ''.join(ch*128 for ch in sequence)==o['teachers']
        cells.append(dict(start=starts[j],stop=stops[j],teachers=dict(Counter(o['teachers'])),sequence=sequence,
                          anchor=j in anchors,paid=len(teaching[j]),exact=valid,false=bool(stops[j] and not valid),
                          wrong=wrong[j],live=live[j],idle=starts[j] if starts[j] is not None else 2048,
                          test=lower[j],pair=[a,b] if teaching[j] else None,table=q[1]))
    assert record['costs']==dict(costs)
    correct = {j for j,q in enumerate(cells) if q['exact']}
    return dict(cells=cells,paths=[{j,(j+2)%8}<=correct for j in N],exact=len(correct),
                indirect=len(correct-set(anchors)),wrong=sum(wrong),false=sum(c['false'] for c in cells),
                ready=sum(t is not None for t in stops),blocks=blocks,lower=sum(lower),live=sum(blocks),
                late=sum(blocks[12:]),test=sum(high),high=high,swaps=swaps,costs=dict(costs))


def verify(seed,prior_item,layout,saved,times):
    origin = str(int(seed)-300)
    top = single.prepare(origin,prior_item)[8:]
    mapping = prior_item['mapping']
    for j,state in enumerate(top):
        assert set(check.PAIRS[state[0]])=={mapping[j],mapping[(j+2)%8]} and state[1]=='0110'
    order,initial,rows = regenerate(seed,prior_item,saved['stream'])
    rings,plans = plan(mapping)
    records = saved['records']
    assert set(records)==set(plans)==set(times)
    stats = {}
    totals = Counter()
    for arm,labels in plans.items():
        rec = records[arm]
        stats[arm] = inspect(rec,rows,order,initial,top,mapping,labels,arm.startswith('Early'))
        assert 0<times[arm]<float('inf')
        for j in labels:
            assert rec['logs'][j]==records['Direct']['logs'][j]
        costs = stats[arm]['costs']
        totals.update(checks=costs['checks'],frozen=costs['frozen'],upper=16384,
                      lower_labels=costs['direct'],upper_labels=costs['queried'],probes=20480)
    assert all(sum(stats['Split'+n]['costs']['direct'] for n in ('1','2'))==
               sum(stats[v+n]['costs']['direct'] for n in ('1','2')) for v in ('Together','Early'))
    assert layout==dict(base=int(origin),prior=prior_item['records']['Ready']['costs'],
          mapping=mapping,top=top,components=rings,layout=order,initial=initial,plans=plans,stats=stats)
    return totals


def report(layouts):
    def good(x):
        w = x['swaps']
        return (x['exact']>=7 and x['paths'].count(False)<=2 and x['late']<=819 and
                x['test']<=409 and x['lower']<=409 and w['conflicts']>=1800 and
                w['joint']>=w['conflicts']-w['conflicts']//5 and w['noise_flips']<=409)
    def total(k):
        out = Counter()
        for entry in layouts.values():
            row = entry['stats'][k]
            for key in ('wrong','false','exact','indirect','test','live','late','lower','ready'):
                out[key] += row[key]
            for key in ('active','direct','external'):
                out[key] += row['costs'][key]
        return dict(out)
    reference = all(good(x['stats']['Direct']) for x in layouts.values())
    direct = total('Direct')
    decisions = {}
    for n in ('1','2'):
        split = total('Split'+n)
        early = total('Early'+n)
        together = total('Together'+n)
        passed = split['direct']<=direct['direct']/2
        for seed in layouts.values():
            m = seed['stats']
            a = m['Split'+n]
            passed &= (good(a) and a['indirect']>=5 and a['wrong']+a['false']==0
                       and a['test']<=m['Direct']['test']+409)
        coverage = together['exact']<split['exact'] and together['test']>split['test']
        delay = early['active']>split['active'] and early['wrong']>split['wrong'] and early['test']>split['test']
        decisions[n] = dict(split=split,early=early,together=together,success=passed,
                            coverage=coverage,waiting=delay,cheaper=direct['external']>split['external'])
    verdict = 'pass' if decisions['1']['success'] and decisions['2']['success'] else 'fail'
    return dict(reference=reference,direct=direct,placements=decisions,
                verdict=verdict if reference else 'inconclusive')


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
        jobs = [pool.submit(verify,s,prior_data[str(int(s)-300)],layouts[s],logs[s],cpu[s]) for s in SEEDS]
        for seed,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(seed,'verified',flush=True)
    assert report(layouts)==summary['decision']
    print('Verified C80, new inputs, connected components, requests, readiness, votes, swaps, gates and viewer',
          dict(totals))


if __name__=='__main__':
    main()
