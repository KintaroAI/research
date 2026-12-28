"""C92 self-review by independent transition histories and explicit release choices."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import check_margin_stop as c89
from check_margin_stop import c85,audit,check,single,N,COUNTS,Histogram,pattern,forecasts,PAIRS,base_id

SEEDS = c89.SEEDS+('9201','9202','9203','9204')
ARMS = ('Margin','Ranked')


def changed(h):
    part = Histogram(0,[0]*24)
    part.start = h.start
    for (a,b,q),n in h.bank.items():
        if a!=b:
            part.bank[a,b,q] = n
    part.solve()
    return part


def inspect_cell(arm,log,initial,j,x,delta,accepted,order,signs,first):
    target = sorted((order[j],order[(j+1)%8]))
    key = PAIRS.index(tuple(target))
    goal = ''.join(str((a+b+signs[j]+first[j])%2) for a in (0,1) for b in (0,1))
    frontier = {i:Histogram(i,x[0]) for i in check.bank_ids(initial)}
    counts = Counter(created=6)
    history = []
    stop = None
    def leader():
        return max(frontier,key=lambda i:(frontier[i].rank,-i))
    def state(k):
        h = frontier[k]
        return [k,h.vote,not h.rank[0],0]
    def digest():
        records = [frontier[k].entry(k) for k in sorted(frontier)]
        return sha256(json.dumps(records,separators=(',',':')).encode()).hexdigest()
    for t in range(1024):
        chosen = leader()
        challenger = min((v.age,i) for i,v in frontier.items() if i!=chosen)[1]
        assert log['trace'][t]==[[chosen,challenger],*state(chosen)[1:]]
        if accepted[t]:
            for k in (chosen,challenger):
                frontier[k].append(pattern(x[t-1 if t else 0],k),pattern(x[t],k),delta[t])
        if (t+1)%128:
            continue
        saved = log['blocks'][t//128]
        best = leader()
        rank = [sum(x[h-1][i]!=x[h][i] for h in range(1,t+1) if delta[h]) for i in range(24)]
        ranked = sorted(range(24),key=lambda i:(-rank[i],i))
        top = PAIRS.index(tuple(sorted(ranked[:2])))
        selected = best if arm=='Margin' else top
        rule = frontier.get(selected)
        check_ = dict(lead=rank[ranked[1]]-rank[ranked[2]],top=ranked[:3],ready=False)
        if rule is not None:
            check_ = c89.criterion(rule,changed(rule),selected,rank)
            counts['fit_sorts'] += 1
        if arm=='Ranked':
            if rule is not None:
                assert check_.pop('matches')
                check_.update(state=state(selected),seen=rule.age)
            check_['present'] = rule is not None
            assert saved['candidate']==check_ and saved['original']==state(best)
        if check_['ready'] and t<1023:
            stop = t+1
        winner = selected if stop else best
        decision = check_ if arm=='Margin' or stop else None
        assert saved['test']==decision
        assert saved['state']==state(winner) and saved['seen']==frontier[winner].age and saved['digest']==digest()
        snapshot = dict(pair=list(PAIRS[winner]),table=frontier[winner].vote,seen=frontier[winner].age,
                  exact=winner==key and frontier[winner].vote==goal,present=key in frontier,test=decision)
        if arm=='Ranked':
            snapshot['candidate'] = check_
        history.append(snapshot)
        revision = saved['revision']
        if t==1023 or stop:
            assert revision is None
            break
        counts['sorts'] += 1
        counts['support'] += t>=255
        incumbent = frontier[best]
        reserve = set(PAIRS[best]) if t>=255 and incumbent.safe else set()
        if t==127:
            assert revision['decision'] is None
        else:
            assert revision['decision']==dict(seen=incumbent.age,errors=incumbent.minimum,
                    supported=incumbent.safe,reserved=bool(reserve),override=bool(reserve-set(ranked[:4])))
        links = sorted(sorted(ranked,key=lambda i:i not in reserve)[:4])
        assert revision['links']==links and revision['scores']==dict(cochanges=rank)
        ids = check.bank_ids(links)
        counts['created'] += len(set(ids)-frontier.keys())
        frontier = {i:frontier[i] if i in frontier else Histogram(i,x[0]) for i in ids}
        assert revision['digest']==digest()
    end = t+1
    assert len(log['trace'])==end and len(log['blocks'])==len(history)
    counts.update(active=end,updates=sum(accepted[:end]))
    def detail(i):
        if i in frontier:
            return c89.detail((frontier[i],changed(frontier[i])))
    cell = dict(target=target,goal=goal,blocks=history,stop=stop,bad=bool(stop and not history[-1]['exact']),
        missing='.' in frontier[winner].vote,updates=counts['updates'],leader=detail(winner),intended=detail(key))
    return cell,counts


def inspect(arm,rec,practice,tests,top,mapping,initial,order,signs,rings):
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
        cell,counts = inspect_cell(arm,log,initial[j],j,x,signals,ok,order,signs,practice[0][2])
        totals.update(counts)
        cells.append(cell)
        for i in range(1024):
            active = i<counts['active']
            assert rec['toggles'][i][j]==(str(signals[i]) if active else '.')
            assert rec['accepted'][i][j]==(str(ok[i]) if active else '.')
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
    attempts = t//128
    costs = dict(lower=t*2,upper=8192,observations=t*24,sorts=totals['sorts'],readiness=attempts,
        support=totals['support'],peak=48,created=totals['created'],extra_previous=updates,
        initial_patterns=totals['created'],delta_tests=5*updates,reports=8192,
        broadcasts=2*t,packets=32,packet_bits=192,closure=16)
    if arm=='Ranked':
        costs.update(lookups=attempts,fit_sorts=totals['fit_sorts'])
    assert rec['costs']==costs
    if arm=='Margin':
        costs.update(lookups=0,fit_sorts=attempts)
    costs.update(active=t,frozen=8192-t,margin_sorts=attempts)
    frozen = audit.test_scores(tests,final,top,mapping,signs,order,rings,offsets,rec['swaps'])
    return dict(cells=cells,blocks=blocks,costs=costs,frozen=frozen)


def impact(records,stats,probes):
    effects = []
    for j in N:
        a,b = [stats[n]['cells'][j] for n in ARMS]
        x,y = [records[n]['logs'][j] for n in ARMS]
        n = len(y['blocks'])
        assert y['trace']==x['trace'][:128*n]
        for left,right in zip(x['blocks'][:n],y['blocks'],strict=True):
            assert left['state']==right['original'] and left['digest']==right['digest']
        action = y['blocks'][-1]
        swap = action['state'][0]!=action['original'][0]
        assert not swap or b['stop']
        immediate = int(b['blocks'][-1]['exact'])-int(a['blocks'][n-1]['exact'])
        lasting = int(b['blocks'][-1]['exact'])-int(a['blocks'][-1]['exact'])
        effects.append(dict(override=swap,immediate=immediate,lasting=lasting,
                           saved=len(x['trace'])-len(y['trace'])))
    def compare(errors):
        a,b = errors
        return dict(fixed=len(a-b),lost=len(b-a))
    live = compare([{(i,j) for i,r in enumerate(records[arm]['reports']) for j in N if r[j]=='0'} for arm in ARMS])
    frozen = compare([{(i,j) for i,r in enumerate(records[arm]['swaps']['normal']) for j in N
                       if int(r[j])!=probes[i][3][j]} for arm in ARMS])
    return dict(events=effects,live=live,frozen=frozen)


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
    assert set(resources)==set(COUNTS) and (reference is None)==seed.startswith('92')
    stats = {}
    totals = Counter()
    for k in COUNTS:
        stats[k] = {}
        records = saved['walks'][k]['records']
        assert set(resources[k])==set(records)==set(ARMS)
        if reference:
            control = reference['walks'][k]
            assert reference['probes']==saved['probes'] and control['rows']==saved['walks'][k]['rows']
            assert control['records']['Margin']==records['Margin']
        for arm in ARMS:
            rec = records[arm]
            m = resources[k][arm]
            assert 0<m['seconds']<float('inf') and len(m['bytes'])==8 and min(m['bytes'])>0
            item = inspect(arm,rec,walks[k],probes,top,mapping,initial,order,signs,rings)
            stats[k][arm] = item
            c = item['costs']
            totals.update(reports=8192,checks=c['lower'],returns=c['broadcasts'],packets=32,closure=16,
                          probes=20480,taught=c['extra_previous'],frozen=c['frozen'])
        stats[k]['impact'] = impact(records,stats[k],probes)
    assert layout==dict(base=int(old),prior=prior['records']['Ready']['costs'],layout=order,
        initial=initial,signs=signs,mapping=mapping,top=top,components=rings,rounds=packets,stats=stats)
    return totals


def report(layouts):
    result = {}
    for count in COUNTS:
        checks = {}
        for seed,x in layouts.items():
            data = x['stats'][count]
            row = {}
            for arm in ARMS:
                u = data[arm]
                f = u['frozen']
                p = f['swaps']
                late = u['blocks'][6]+u['blocks'][7]
                acceptable = all([f['exact']>=7,f['paths'].count(False)<=2,f['lower']<=409,f['test']<=409,
                    p['conflicts']>=1800,p['joint']>=p['conflicts']-p['conflicts']//5,p['noise_flips']<=409])
                row[arm] = dict(transfer=acceptable,useful=acceptable and late<=409)
            a,b = data['Margin']['frozen'],data['Ranked']['frozen']
            e = data['impact']
            risk = sum(v['immediate']<0 or v['lasting']<0 for v in e['events'])
            bad = sum(q['stop'] is not None and not q['blocks'][-1]['exact'] for q in data['Ranked']['cells'])
            gain = e['frozen']['fixed']-e['frozen']['lost']
            row.update(safe=risk+bad==0 and gain>=0,upgrades=sum(q['lasting']==1 for q in e['events']),
                       preserved=a['exact']<=b['exact'] and a['paths'].count(False)>=b['paths'].count(False),
                       gain=gain,live=e['live']['fixed']-e['live']['lost'],saved=sum(q['saved'] for q in e['events']))
            checks[seed] = row
        groups = {}
        for name,ids in [('replay',SEEDS[:8]),('fresh',SEEDS[8:])]:
            total = Counter()
            for seed in ids:
                total.update({k:v for k,v in checks[seed].items() if k not in ARMS})
            safe = total['safe']==len(ids)
            benefit = all([safe,total['preserved']==len(ids),total['upgrades']>=1,total['gain']>=1,
                           total['live']>=0,total['saved']>=0])
            groups[name] = dict(safe=safe,benefit=benefit)
        result[count] = dict(checks=checks,groups=groups,safe=groups['fresh']['safe'] and groups['replay']['safe'],
                             benefit=groups['fresh']['benefit'] and groups['replay']['benefit'])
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
        'fcc7435edbacfca4d782495e027b4a6ae8ece4e81c06667cd83a6a45382f3a1e')
    blob = (args.prior/'evidence.json').read_bytes()
    assert sha256(blob).hexdigest()=='99cdf8f718e2b6e649db85bc22df9928d5082503eab267da6d7b4ab1e3113d66'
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
    print('Checked pinned starts, C89 replay, eligible pairs, active prefixes, gains, losses, budgets,',
          'transfer, decision thresholds, hashes and viewer data',dict(totals))


if __name__=='__main__':
    main()
