"""C89 self-review. Rebuild full C87 histories and check frozen prefixes and forecasts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_agreeing_readers as c87
from check_agreeing_readers import c85,audit,check,single,N,COUNTS,Histogram,pattern,forecasts,PAIRS

SEEDS = c87.SEEDS+('8901','8902')
ARMS = ('Never','Margin','Yoked')


def base_id(seed):
    return {'8901':'8003','8902':'8004'}.get(seed,'80'+seed[-2:])


def permutation(seed):
    rng = Random('margin-'+seed)
    p = rng.sample(list(N),k=8)
    while any(a==b for a,b in enumerate(p)):
        p = rng.sample(list(N),k=8)
    return p


def recover(k,t,log,links,x,labels,accepted):
    """Recount the transition histogram since the last entry of this pair."""
    begin = t//128
    while begin and set(PAIRS[k])<=set(links[begin-1]):
        begin -= 1
    if begin==t//128:
        return None
    full = Histogram(k,x[0])
    changes = Histogram(k,x[0])
    for i in range(begin*128,t):
        if accepted[i] and k in log['trace'][i][0]:
            a = pattern(x[max(0,i-1)],k)
            b = pattern(x[i],k)
            full.observed.update((a,b))
            full.bank[a,b,labels[i]] += 1
            if a!=b:
                changes.bank[a,b,labels[i]] += 1
    full.solve()
    changes.solve()
    assert full.vote==changes.vote
    return full,changes


def criterion(full,changes,key,rank):
    order = sorted(range(24),key=lambda i:(-rank[i],i))
    # Ignore identical endpoints when computing the evidence for one fit over another.
    residuals = sorted(changes.costs)
    gap = residuals[1]-residuals[0]
    lead = rank[order[1]]-rank[order[2]]
    matches = list(PAIRS[key])==sorted(order[:2])
    complete = full.age>=32 and len(full.observed)==4 and '.' not in full.vote
    permitted = (complete and gap>3 and
                 min(rank[i] for i in PAIRS[key])>3+max(rank[i] for i in range(24) if i not in PAIRS[key]))
    return dict(costs=sorted(full.costs)[:2],gap=gap,lead=lead,top=order[:3],matches=matches,
                coverage=complete,ready=permitted)


def detail(histograms):
    if histograms is None:
        return None
    h,d = histograms
    return dict(seen=h.age,table=h.vote,changed=d.age,errors=h.minimum,informative_errors=d.minimum)


def inspect_cell(arm,log,initial,j,control,x,signals,accepted,deadline,order,signs,first):
    if arm=='Never':
        c87.replay(log,initial,x,signals,accepted)
    target = sorted((order[j],order[(j+1)%8]))
    key = PAIRS.index(tuple(target))
    goal = ''.join(str((a+b+signs[j]+first[j])%2) for a in (0,1) for b in (0,1))
    start = [initial]
    count = 6
    history = []
    stop = None
    nsorts = protect = 0
    for n,expected in enumerate(control['blocks'],1):
        t = 128*n
        block = log['blocks'][n-1]
        for name in ('state','digest','seen'):
            assert block[name]==expected[name]
        chosen,vote = block['state'][:2]
        test = None
        if arm=='Margin':
            full,changed = recover(chosen,t,log,start,x,signals,accepted)
            assert full.vote==vote and full.age==block['seen']
            rank = [sum(x[h-1][i]!=x[h][i] for h in range(1,t) if signals[h]) for i in range(24)]
            test = criterion(full,changed,chosen,rank)
            if t<1024 and test['ready']:
                stop = t
        elif arm=='Yoked' and deadline==t:
            stop = t
        if arm!='Never':
            assert block['test']==test
        history.append(dict(pair=list(PAIRS[chosen]),table=vote,seen=block['seen'],
                            exact=chosen==key and vote==goal,present=set(target)<=set(start[-1]),test=test))
        if stop or t==1024:
            assert block['revision'] is None
            break
        assert block['revision']==expected['revision']
        nsorts += 1
        protect += t>=256
        new = block['revision']['links']
        count += len(set(check.bank_ids(new))-set(check.bank_ids(start[-1])))
        start.append(new)
    assert log['trace']==control['trace'][:t] and len(log['blocks'])==t//128
    if arm=='Yoked':
        assert stop==deadline
    info = detail(recover(chosen,t,log,start,x,signals,accepted))
    assert info['table']==vote and info['seen']==block['seen']
    wanted = detail(recover(key,t,log,start,x,signals,accepted))
    cell = dict(target=target,goal=goal,blocks=history,stop=stop,bad=bool(stop and not history[-1]['exact']),
                missing='.' in vote,updates=sum(accepted[:t]),leader=info,intended=wanted)
    return cell,dict(created=count,support=protect,sorts=nsorts,active=t,updates=cell['updates'])


def inspect(arm,rec,baseline,practice,tests,top,mapping,initial,order,signs,rings,deadline):
    packets = audit.rounds(mapping,practice[0][2])
    assert rec['rounds']==packets
    offsets = [v[1] for v in packets[-1]]
    inverse = [mapping.index(i) for i in range(24)]
    x = [r[0] for r in practice]
    flips = [[0]*8]+[[int(a!=b) for a,b in zip(cur[3],prev[3],strict=True)]
                     for cur,prev in zip(practice[1:],practice)]
    assert len(rec['logs'])==8
    assert all(len(rec[k])==1024 for k in ('sent','upper','reports','broadcast','toggles','accepted'))
    totals = Counter()
    cells = []
    for j,log in enumerate(rec['logs']):
        signals = [int(line[j]+line[j-2]==2) for line in flips]
        ok = [int(line[j]+line[j-2]!=1) for line in flips]
        cell,counts = inspect_cell(arm,log,initial[j],j,baseline['logs'][j],x,signals,ok,
                                   deadline[j],order,signs,practice[0][2])
        totals.update(counts)
        cells.append(cell)
        for i in range(1024):
            active = i<counts['active']
            assert rec['toggles'][i][j]==(str(signals[i]) if active else '.')
            assert rec['accepted'][i][j]==(str(ok[i]) if active else '.')
    if arm!='Never':
        assert rec['stops']==[c['stop'] for c in cells]
    blocks = [0]*8
    final = [log['blocks'][-1]['state'] for log in rec['logs']]
    for t,(bits,noise,_,goal) in enumerate(practice):
        leaders = []
        for j,log in enumerate(rec['logs']):
            if t<len(log['trace']):
                paid,*state = log['trace'][t]
                leaders.append([paid[0],*state])
            else:
                leaders.append(final[j])
        raw = forecasts(leaders,bits)
        msg = [int(raw[j]!=offsets[j]) if t else raw[j] for j in N]
        output = forecasts(top,[(msg+noise)[h] for h in inverse])
        correct = [int(a==b) for a,b in zip(goal,output,strict=True)]
        blocks[t//128] += correct.count(0)
        for key,expected in zip(('sent','upper','reports','broadcast'),
                                (msg,output,correct,flips[t] if t else goal),strict=True):
            assert list(map(int,rec[key][t]))==expected
    t = totals['active']
    updates = totals['updates']*2
    attempts = t//128 if arm!='Yoked' else 0
    costs = dict(lower=t*2,upper=8192,observations=t*24,sorts=totals['sorts'],readiness=attempts,
        support=totals['support'],peak=48,created=totals['created'],extra_previous=updates,
        initial_patterns=totals['created'],delta_tests=5*updates,reports=8192,
        broadcasts=2*t,packets=32,packet_bits=192,closure=16)
    assert rec['costs']==costs
    costs.update(active=t,frozen=8192-t,margin_sorts=attempts if arm=='Margin' else 0)
    frozen = audit.test_scores(tests,final,top,mapping,signs,order,rings,offsets,rec['swaps'])
    return dict(cells=cells,blocks=blocks,costs=costs,frozen=frozen)


def verify(seed,prior,reference,layout,saved,resources):
    old = base_id(seed)
    top = single.prepare(old,prior)[8:]
    mapping = prior['mapping']
    for j,state in enumerate(top):
        assert state[1]=='0110' and set(PAIRS[state[0]])=={mapping[j],mapping[(j+2)%8]}
    order,signs,initial,walks,probes = c85.regenerate(seed,prior,saved,saved)
    rings = [list(range(i,8,2)) for i in (0,1)]
    rings.sort(key=lambda r:min(mapping[j] for j in r))
    packets = audit.rounds(mapping,walks['1'][0][2])
    assert set(resources)==set(COUNTS) and (reference is None)==seed.startswith('89')
    donor = permutation(seed)
    stats = {}
    totals = Counter()
    for k in COUNTS:
        stats[k] = {}
        records = saved['walks'][k]['records']
        assert set(resources[k])==set(records)==set(ARMS)
        if reference:
            control = reference['walks'][k]
            assert reference['probes']==saved['probes'] and control['rows']==saved['walks'][k]['rows']
            assert control['records']['Agree']==records['Never']
        deadline = [None]*8
        for arm in ARMS:
            rec = records[arm]
            m = resources[k][arm]
            assert 0<m['seconds']<float('inf') and len(m['bytes'])==8 and min(m['bytes'])>0
            if arm=='Yoked':
                deadline = [stats[k]['Margin']['cells'][j]['stop'] for j in donor]
            item = inspect(arm,rec,records['Never'],walks[k],probes,top,mapping,initial,order,signs,rings,deadline)
            stats[k][arm] = item
            c = item['costs']
            totals.update(reports=8192,checks=c['lower'],returns=c['broadcasts'],packets=32,closure=16,
                          probes=20480,taught=c['extra_previous'],frozen=c['frozen'])
        assert stats[k]['Margin']['costs']['active']==stats[k]['Yoked']['costs']['active']
    assert layout==dict(base=int(old),prior=prior['records']['Ready']['costs'],layout=order,
        initial=initial,signs=signs,mapping=mapping,top=top,components=rings,rounds=packets,stats=stats,donor=donor)
    return totals


def report(layouts):
    result = {}
    for count in COUNTS:
        checks = {}
        for seed,x in layouts.items():
            checks[seed] = {}
            for arm in ARMS:
                u = x['stats'][count][arm]
                f = u['frozen']
                p = f['swaps']
                late = u['blocks'][6]+u['blocks'][7]
                acceptable = all([f['exact']>=7,f['paths'].count(False)<=2,f['lower']<=409,f['test']<=409,
                    p['conflicts']>=1800,p['joint']>=p['conflicts']-p['conflicts']//5,p['noise_flips']<=409])
                early = [q for q in u['cells'] if q['stop']]
                checks[seed][arm] = dict(transfer=acceptable,useful=acceptable and late<=409,paths=sum(f['paths']),
                    live=sum(u['blocks']),late=late,test=f['test'],rules=f['exact'],stopped=len(early),
                    saved=sum(1024-q['stop'] for q in early),bad=sum(not q['blocks'][-1]['exact'] for q in early))
        groups = {}
        for name,ids in [('replay',SEEDS[:6]),('fresh',SEEDS[6:])]:
            margins = Counter()
            yoked = Counter()
            losses = 0
            for s in ids:
                m,n = checks[s]['Margin'],checks[s]['Never']
                margins.update(m)
                yoked.update(checks[s]['Yoked'])
                losses += m['rules']<n['rules'] or m['test']>n['test'] or m['paths']<n['paths']
            safe = all([margins['bad']==0,losses==0,2*margins['stopped']>=8*len(ids),
                        4*margins['saved']>=8*1024*len(ids)])
            better = (margins['bad']<yoked['bad'] and margins['test']<yoked['test']
                      and margins['live']<=yoked['live'])
            groups[name] = dict(safe=safe,timing=better)
        result[count] = dict(checks=checks,groups=groups,safe=groups['fresh']['safe'] and groups['replay']['safe'],
                             timing=groups['fresh']['timing'] and groups['replay']['timing'])
    return result


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','prior','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    starts = single.anchors(args.base)
    assert sha256((args.prior/'summary.json').read_bytes()).hexdigest()==(
        'b18e3bdac1b1ded0a0d0ee25c2b1bc6fdbca30bad4c54c6b2acbe8404cc6dd3e')
    blob = (args.prior/'evidence.json').read_bytes()
    assert sha256(blob).hexdigest()=='eaff6e213bfc8a691fadeca17b97505a30d0a9e8625840eba54b4231221112ae'
    references = json.loads(blob)
    output = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        assert name in ('summary.json','resources.json','evidence.json','comparison.html') and name not in output
        raw = (args.out/name).read_bytes()
        assert sha256(raw).hexdigest()==digest
        output[name] = json.loads(raw) if name.endswith('.json') else raw.decode()
    saved,summary,cpu = [output[key+'.json'] for key in ('evidence','summary','resources')]
    assert summary==json.JSONDecoder().raw_decode(output['comparison.html'].split('const DATA=',1)[1])[0]
    layouts = summary['layouts']
    assert set(saved)==set(layouts)==set(cpu)==set(SEEDS)
    totals = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(verify,s,starts[base_id(s)],references.get(s),layouts[s],saved[s],cpu[s]) for s in SEEDS]
        for s,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(s,'verified',flush=True)
    assert report(layouts)==summary['decision']
    print('Checked pinned starts, C87 replay, walks, signs, margins, freezes, releases, budgets,',
          'transfer, decision thresholds, hashes and viewer data',dict(totals))


if __name__=='__main__':
    main()
