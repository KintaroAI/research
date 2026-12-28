"""C87 self-review with explicit transition histograms and independently placed masks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_transition_votes as c85
from check_transition_votes import audit,check,single,N,COUNTS,Histogram,pattern,forecasts,PAIRS

SEEDS = c85.SEEDS+('8701','8702')
ARMS = ('All','Agree','Shuffled')


def schedule(seed,k,rows):
    result = {n:[] for n in ARMS}
    for j in N:
        upper = [v[3] for v in rows]
        shared = [1]
        for old,new in zip(upper,upper[1:]):
            shared.append(int((old[j]^old[j-2])==(new[j]^new[j-2])))
        result['Agree'].append(shared)
        result['All'].append([1]*1024)
        shuffled = [1]+[0]*1023
        for offset in range(0,1024,128):
            first = offset or 1
            source = Random('-'.join(map(str,('agree',seed,k,j,offset))))
            target = sum(shared[first:offset+128])
            places = source.sample(list(range(first,offset+128)),target)
            for t in places:
                shuffled[t] = 1
            assert sum(shuffled[offset:offset+128])==sum(shared[offset:offset+128])
        result['Shuffled'].append(shuffled)
    return result


def replay(log,initial,rows,delta,accepted):
    frontier = {k:Histogram(k,rows[0]) for k in check.bank_ids(initial)}
    allocated = 6
    def decision():
        k = max(frontier,key=lambda i:(frontier[i].rank,-i))
        h = frontier[k]
        return [k,h.vote,not h.rank[0],0]
    def digest():
        entries = [frontier[k].entry(k) for k in sorted(frontier)]
        return sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest()
    assert len(log['trace'])==len(rows)==len(delta)==1024 and len(log['blocks'])==8
    for t,(x,toggle,actual) in enumerate(zip(rows,delta,log['trace'],strict=True)):
        chosen,*state = decision()
        alt = min((v.age,i) for i,v in frontier.items() if i!=chosen)[1]
        assert actual==[[chosen,alt],*state]
        if accepted[t]:
            for i in (chosen,alt):
                frontier[i].append(pattern(rows[max(t-1,0)],i),pattern(x,i),toggle)
        if (t+1)%128:
            continue
        block = log['blocks'][t//128]
        q = decision()
        leader = frontier[q[0]]
        assert block['state']==q and block['seen']==leader.age and block['digest']==digest()
        assert block['ready']==(leader.safe and leader.age>=32)
        change = block['revision']
        if t==1023:
            assert change is None
            continue
        co = [sum(rows[h-1][i]!=rows[h][i] for h in range(1,t+1) if delta[h]) for i in range(24)]
        order = sorted(range(24),key=lambda i:(-co[i],i))
        locked = set(PAIRS[q[0]]) if leader.safe and t>=255 else set()
        if t==127:
            assert change['decision'] is None
        else:
            assert change['decision']==dict(seen=leader.age,errors=leader.minimum,supported=leader.safe,
                reserved=leader.safe,override=bool(locked-set(order[:4])))
        new = sorted(sorted(order,key=lambda i:i not in locked)[:4])
        assert change['links']==new and change['scores']==dict(cochanges=co)
        keep = check.bank_ids(new)
        allocated += len(set(keep)-frontier.keys())
        frontier = {k:frontier[k] if k in frontier else Histogram(k,rows[0]) for k in keep}
        assert change['digest']==digest()
    return decision(),allocated


def refit(k,paid,rows,toggles,masks,j):
    out = {}
    for name in ARMS:
        table = Histogram(k,rows[0])
        for t in paid:
            if masks[name][j][t]:
                table.append(pattern(rows[t-1 if t else 0],k),pattern(rows[t],k),toggles[t])
        out[name] = dict(table=table.vote,errors=table.minimum,seen=table.age)
    return out


def inspect(arm,rec,practice,tests,top,mapping,initial,layout,signs,components,masks):
    packets = audit.rounds(mapping,practice[0][2])
    assert rec['rounds']==packets
    offsets = [v[1] for v in packets[-1]]
    inverse = [mapping.index(i) for i in range(24)]
    assert len(rec['logs'])==8 and len(practice)==1024
    assert all(len(rec[k])==1024 for k in ('sent','upper','reports','broadcast','toggles','accepted'))
    changes = [[] for _ in N]
    counts = [[Counter(),Counter()] for _ in N]
    rows = [x for x,_,_,_ in practice]
    blocks = [0]*8
    for t,(x,extra,y,z) in enumerate(practice):
        lead = [log['trace'][t] for log in rec['logs']]
        raw = forecasts([[pair[0],*rest] for pair,*rest in lead],x)
        msg = [int(raw[j]!=offsets[j]) if t else raw[j] for j in N]
        output = forecasts(top,[(msg+extra)[h] for h in inverse])
        correct = [int(a==b) for a,b in zip(z,output,strict=True)]
        blocks[t//128] += correct.count(0)
        bits = [int(z[j]!=practice[t-1][3][j]) if t else z[j] for j in N]
        accepted = [masks[arm][j][t] for j in N]
        for key,expected in zip(('sent','upper','reports','broadcast','accepted'),
                                (msg,output,correct,bits,accepted),strict=True):
            assert list(map(int,rec[key][t]))==expected
        for j in N:
            flipped = int(t>0 and bits[j]+bits[(j-2)%8]==2)
            assert int(rec['toggles'][t][j])==flipped
            changes[j].append(flipped)
            if t:
                effect = int(y[j]!=practice[t-1][2][j])
                counts[j][accepted[j]][effect,flipped] += 1
    allocated = 0
    cells,final = [],[]
    for j,log in enumerate(rec['logs']):
        q,added = replay(log,initial[j],rows,changes[j],masks[arm][j])
        allocated += added
        final.append(q)
        target = sorted([layout[j],layout[(j+1)%8]])
        goal = ''.join(str((a+b+signs[j]+practice[0][2][j])%2) for a in range(2) for b in range(2))
        true_pair = PAIRS.index(tuple(target))
        starts = [initial[j]]+[b['revision']['links'] for b in log['blocks'][:-1]]
        paid = [i for i,(checked,*_) in enumerate(log['trace']) if true_pair in checked]
        listing = []
        first_time = 0
        for b,(links,h) in enumerate(zip(starts,log['blocks'],strict=True)):
            present = all(i in links for i in target)
            if not present:
                first_time = 128*(b+1)
            p,table = h['state'][:2]
            contacts = [i for i in paid if i//128==b]
            updates = {name:sum(masks[name][j][i] for i in contacts) for name in ARMS}
            listing.append(dict(present=present,checks=len(contacts),updates=updates,pair=list(PAIRS[p]),
                    table=table,seen=h['seen'],ready=h['ready'],exact=p==true_pair and table==goal))
        diagnosis = None
        if listing[-1]['present']:
            recent = [t for t in paid if t>=first_time]
            diagnosis = refit(true_pair,recent,rows,changes[j],masks,j)
            diagnosis.update(chosen=q[0]==true_pair,checks=len(recent))
            if diagnosis['chosen']:
                assert diagnosis[arm]['table']==q[1]
        rejected,accepted = [[b[y,t] for y in (0,1) for t in (0,1)] for b in counts[j]]
        cells.append(dict(blocks=listing,goal=goal,target=target,refit=diagnosis,
            withheld=rejected,accepted=accepted,false_checks=sum(u['ready'] and not u['exact'] for u in listing)))
    updates = 2*sum(map(sum,masks[arm]))
    costs = dict(lower=16384,upper=8192,observations=196608,sorts=56,readiness=64,support=48,
        peak=48,created=allocated,extra_previous=updates,initial_patterns=allocated,
        delta_tests=5*updates,reports=8192,broadcasts=16384,packets=32,packet_bits=192,closure=16)
    assert rec['costs']==costs
    frozen = audit.test_scores(tests,final,top,mapping,signs,layout,components,offsets,rec['swaps'])
    return dict(cells=cells,blocks=blocks,costs=costs,frozen=frozen)


def verify(seed,prior,reference,layout,saved,resources):
    old = '80'+seed[-2:]
    top = single.prepare(old,prior)[8:]
    mapping = prior['mapping']
    for j,state in enumerate(top):
        assert state[1]=='0110' and set(PAIRS[state[0]])=={mapping[j],mapping[(j+2)%8]}
    order,signs,initial,walks,probes = c85.regenerate(seed,prior,saved,saved)
    rings = [list(range(i,8,2)) for i in (0,1)]
    rings.sort(key=lambda r:min(mapping[j] for j in r))
    packets = audit.rounds(mapping,walks['1'][0][2])
    assert set(resources)==set(COUNTS) and (reference is None)==seed.startswith('87')
    stats = {}
    totals = Counter()
    for k in COUNTS:
        stats[k] = {}
        records = saved['walks'][k]['records']
        masks = schedule(seed,k,walks[k])
        assert set(resources[k])==set(records)==set(ARMS)
        if reference:
            control = reference['walks'][k]
            assert reference['probes']==saved['probes'] and control['rows']==saved['walks'][k]['rows']
            assert control['records']['Transitions']=={n:v for n,v in records['All'].items() if n!='accepted'}
        for arm in ARMS:
            rec = records[arm]
            m = resources[k][arm]
            assert 0<m['seconds']<float('inf') and len(m['bytes'])==8 and min(m['bytes'])>0
            assert (m.get('shuffle',0)>0)==(arm=='Shuffled')
            stats[k][arm] = inspect(arm,rec,walks[k],probes,top,mapping,initial,order,signs,rings,masks)
            totals.update(reports=8192,checks=16384,returns=16384,packets=32,closure=16,probes=20480,
                          taught=rec['costs']['extra_previous'])
    assert layout==dict(base=int(old),prior=prior['records']['Ready']['costs'],layout=order,
        initial=initial,signs=signs,mapping=mapping,top=top,components=rings,rounds=packets,stats=stats)
    return totals


def report(layouts):
    decision = {}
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
                checks[seed][arm] = dict(transfer=acceptable,useful=acceptable and late<=409,
                    live=sum(u['blocks']),late=late,test=f['test'],rules=f['exact'])
        def credit(other,metric):
            baseline = {s:c[other] for s,c in checks.items()}
            agree = {s:c['Agree'] for s,c in checks.items()}
            for block in (SEEDS[:4],SEEDS[4:]):
                gains = [baseline[s][metric]-agree[s][metric] for s in block]
                if any(n<0 for n in gains) or gains.count(0)>int(len(block)==4):
                    return False
                if metric=='test' and sum(agree[s]['rules']-baseline[s]['rules'] for s in block)<0:
                    return False
                if metric=='live' and sum(agree[s]['late']-baseline[s]['late'] for s in block)>0:
                    return False
            return True
        comparisons = {n:dict(live=credit(n,'live'),frozen=credit(n,'test')) for n in ('All','Shuffled')}
        decision[count] = dict(checks=checks,comparisons=comparisons,
                timing=all(v['frozen'] for v in comparisons.values()),live=all(v['live'] for v in comparisons.values()))
    return decision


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
        'b4a88ab6918b63ceed6d51ec4fe67ab915c273bd7d89d784587b57467e49f781')
    blob = (args.prior/'evidence.json').read_bytes()
    assert sha256(blob).hexdigest()=='46a8ff394019ab6d9814319c8361e8fcd0203d93ffcbf88faa9fb361437a0710'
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
        jobs = [pool.submit(verify,s,starts['80'+s[-2:]],references.get(s),layouts[s],saved[s],cpu[s]) for s in SEEDS]
        for s,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(s,'verified',flush=True)
    assert report(layouts)==summary['decision']
    print('Checked pinned starts, C85 replay, walks, masks, transitions, signs, access, leadership, refits,',
          'transfer, decision thresholds, hashes and viewer data',dict(totals))


if __name__=='__main__':
    main()
