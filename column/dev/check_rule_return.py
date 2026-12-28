"""C100 self-review. Rebuild all slots, checks, decisions and emitted bits offline."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import check_reopen_practice as c98
from check_reopen_practice import N,PAIRS,Histogram,pattern,c89,forecasts,single,c95
from check_reopen_practice import bits,state_bit,classify,SEEDS,COUNT

CASES = ('Stay','Return','Novel','Mixed')
ARMS = ('Relearn','Probe','Blind','Recall')


def equivalent(rec):
    """Price on-demand queries over a recorded C98 Relay trace."""
    queries = 0
    for j,lessons in enumerate(rec['logs']):
        expected = [h['wake'] for h in lessons]
        observed = []
        practicing = {n for h in lessons for n in range(h['wake']+1,(h['stop'] or COUNT)+1)}
        for n,report in enumerate(rec['reports'],1):
            if n in practicing:
                continue
            if report[j]==report[j-2]=='0':
                queries += 1
                if report[j-4]==report[j-6]=='1':
                    observed.append(n)
        assert expected==observed
    return queries


def regenerate(seed,prior,old,archive,source,past,saved):
    spec,previous = c98.regenerate(seed,prior,old,archive,past)
    assert spec=={k:v for k,v in source.items() if k!='metrics'}
    a,b = spec['cases']['Stable'],spec['cases']['Opposite']
    frozen = past['cases']['Opposite']['Relay']
    score = c98.verify_case('Relay',frozen,spec,b,list(c98.data(previous,spec,'Opposite')))
    assert score==source['metrics']['Opposite']['Relay'] and score['test']['status']==[0]*8
    slots = []
    for j,log in enumerate(frozen['logs']):
        assert len(log)==int(j in b['changed']) and (not log or log[0]['stop'])
        slots.append(spec['start'][j] if log else None)
    requests = {k:equivalent(v['Relay']) for k,v in past['cases'].items()}
    q = requests['Opposite']
    replay = dict(score['costs'],checking=0,accepted=0,queries=q,hops=q*8,relay=q*4)
    order = b['changed']
    rng = Random('return-'+seed)
    switch = rng.randrange(2,130)
    free = set(range(24))
    for pair in a['pairs']+b['pairs']:
        free.difference_update(pair)
    replacements = rng.sample(sorted(free),k=2)
    draws = [rng.randrange(2),rng.randrange(2)]
    tasks = {}
    for key,choices in zip(CASES,['BB','AA','CC','AC'],strict=True):
        pairs = list(b['pairs'])
        signs = list(b['signs'])
        returning,novel = [],[]
        for i,(code,j) in enumerate(zip(choices,order,strict=True)):
            if code=='A':
                pairs[j],signs[j] = a['pairs'][j],a['signs'][j]
                returning.append(j)
            elif code=='C':
                pairs[j] = sorted([replacements[i]]+[v for v in b['pairs'][j] if v in a['pairs'][j]])
                signs[j] = draws[i]
                assert len(pairs[j])==2 and pairs[j] not in (a['pairs'][j],b['pairs'][j])
                novel.append(j)
        changed = [] if key=='Stay' else order
        affected = [j for j in N if j in changed or (j+2)%8 in changed]
        tasks[key] = dict(changed=changed,returning=returning,novel=novel,affected=affected,pairs=pairs,signs=signs)
    forbidden = {v[:24] for v in prior['lower']+archive['stream']+archive['probes']+past['rows']}
    forbidden.update(v[p:p+24] for block in prior['sources'].values() for v in block for p in [0,24])
    forbidden.update(v[:24] for walk in archive['walks'].values() for v in walk['rows'])
    assert len(saved['rows'])==1792
    x = previous[COUNT-1][0]
    rows = []
    for i,scene in enumerate(saved['rows']):
        if i<COUNT:
            ids = rng.sample(list(range(24)),4)
            x = [(v+(j in ids))%2 for j,v in enumerate(x)]
        else:
            x = [rng.randrange(2) for _ in range(24)]
            while bits(x) in forbidden:
                x = [rng.randrange(2) for _ in range(24)]
        noise = [rng.randrange(2) for _ in range(16)]
        assert bits(x+noise)==scene
        forbidden.add(bits(x))
        rows.append((x,noise))
    return dict(switch=switch,base=spec['base'],top=spec['top'],mapping=spec['mapping'],gauge=spec['gauge'],
        cases=tasks,start=frozen['end'],slots=slots,replay=replay),rows,requests


def stable(spec):
    return dict(spec,cases=dict(spec['cases'],Stable=spec['cases']['Stay']))


def verify_sender(j,arm,rec,spec,task,rows,live,counts,moves):
    """Use a cycle's reports and reconstruct C98 histograms on each actual restart."""
    log = rec['logs'][j]
    initial = spec['start'][j]
    state = initial
    slot = None if arm=='Relearn' else spec['slots'][j]
    bank = None
    cursor = 0
    trials,events,lessons = [],[],[]
    pending = False
    release = None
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
            report = rec['reports'][t-1]
            code = ''.join(report[k] for k in (j,j-2,j-4,j-6))
            counts['queries']+=code.startswith('00')
            if pending:
                value = guess if code.startswith('11') else 1-guess if code=='0011' else None
                candidate = state_bit(slot,x)
                trials[-1]['checks'].append([candidate,value])
                counts['checking']+=1
                e['paid']+=1
                if value is None:
                    continue
                counts['accepted']+=1
                e['accepted']+=1
                e['matches']+=int(candidate==value)
                e['bad_evidence']+=int(value!=y[j]^spec['gauge'][j])
                if e['accepted']!=4:
                    continue
                restore = arm=='Blind' or (arm=='Recall' and e['matches']==4)
                pending = False
                anchor = value
            else:
                if code!='0011':
                    continue
                release = None
                trials.append(dict(wake=t,decision=None,slot=slot,checks=[],restore=None))
                e = dict(wake=t,decision=None,result=None,restore=None,correct_use=None,paid=0,matches=0,
                         accepted=0,bad_evidence=0,samples=trials[-1]['checks'],false=t<spec['switch'] or j not in task['changed'])
                events.append(e)
                if slot is not None:
                    pending = True
                    continue
                restore = False
                anchor = 1-guess
            trials[-1].update(decision=t,restore=restore)
            e.update(decision=t,restore=restore)
            if restore:
                state,slot = slot,None
                e['result'] = classify(state,task,spec['gauge'],j)
                if t<COUNT:
                    e['correct_use'] = state_bit(state,rows[t][0])==(rows[t][2][j]^spec['gauge'][j])
                release = t
                continue
            if arm!='Relearn':
                slot = state
            h = log[cursor]
            cursor += 1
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
            lessons.append(dict(wake=t,stop=None,attempts=0,anchor_error=bool(anchor^y[j]^spec['gauge'][j]),result=None))
        else:
            age = t-start
            counts['active']+=1
            lessons[-1]['attempts']+=1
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
                    lessons[-1].update(stop=t,result=classify(state,task,spec['gauge'],j))
                    moves[t,j] = -1
                    release = t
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
    assert trials==rec['events'][j] and slot==rec['slots'][j]
    correct = classify(state,task,spec['gauge'],j)==0
    return dict(events=events,lessons=lessons,active=sum(e['attempts'] for e in lessons),
       checking=sum(e['paid'] for e in events),accepted=sum(e['accepted'] for e in events),untouched=state==initial,
       identity=list(PAIRS[state[0]])==task['pairs'][j],correct=correct,
       released=release+1-spec['switch'] if release and correct else None)


def verify_case(arm,rec,spec,task,rows):
    assert len(rows)==1792 and len(rec['end'])==len(rec['logs'])==len(rec['events'])==len(rec['slots'])==8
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
    for i,(_,noise,_,target) in enumerate(rows[:COUNT]):
        output = forecasts(spec['top'],[(live[i]+noise)[v] for v in slots])
        correct = [int(u==v) for u,v in zip(output,target,strict=True)]
        assert rec['sent'][i]==bits(live[i]) and rec['upper'][i]==bits(output) and rec['reports'][i]==bits(correct)
        losses.update((i+1,j) for j in N if not correct[j])
    prior = {(t,j) for t,j in losses if t<spec['switch']}
    failed = {(t,j) for t,j in losses-prior if j in task['affected']}
    a,b=counts['active'],counts['updates']
    checked,demand = counts['checking'],counts['queries']
    costs=dict(active=a,checking=checked,accepted=counts['accepted'],lower=2*a+2*checked,updates=b,
         frozen=10240-a-checked,upper=10240,scores=a*24,functions=b*5,previous=b,
         readiness=counts['readiness'],fits=counts['fits'],sorts=counts['sorts'],
         assigned=counts['assigned'],created=counts['created'],peak=peak,reports=10240,
         returns=20480,relay=4*demand,queries=demand,hops=demand*8,changes=2*a)
    assert rec['costs']==costs
    test = c98.evaluate(rec['end'],stable(spec),task,rows[COUNT:],rec['probe'])
    for j,c in enumerate(cells):
        affected = [j,(j-2)%8] if j in task['changed'] else []
        times = [t for t,i in failed if i in affected]
        c.update(live=len(times),late=sum(t>1024 for t in times),test=sum(test['upper'][i] for i in affected),
                 first8=sum(t<spec['switch']+8 for t in times),first32=sum(t<spec['switch']+32 for t in times))
    return dict(cells=cells,test=test,costs=costs,before=len(prior),outside=len(losses-prior-failed))


def paid_prefix(records):
    """Outputs are paired only until an earlier decision changes one sender."""
    first = records['Probe']
    alarms = [e['wake'] for events in first['events'] for e in events]
    choices = [e['decision'] for events in first['events'] for e in events if e['decision']]
    for arm in ('Relearn','Blind','Recall'):
        row = records[arm]
        last = min(alarms if arm=='Relearn' else choices,default=COUNT)
        for k in ['reports','sent','upper']:
            assert row[k][:last]==first[k][:last]
        for j in N:
            def prefix(history):
                return [(e['wake'],e['slot'],e['checks'][:last-e['wake']]) for e in history[j] if e['wake']<=last]
            if arm!='Relearn':
                assert prefix(row['events'])==prefix(first['events'])


def timing(cpu,events,logs):
    ticks = set(range(128,1281,128))
    ticks.update(e[k] for es in events for e in es for k in ('wake','decision') if e[k])
    ticks.update(h['stop'] for log in logs for h in log if h['stop'])
    assert sorted(ticks)==[n for n,size in cpu['bytes'] if size>0] and 0<cpu['seconds']<float('inf')


def verify(seed,prior,old,archive,source,past,saved,layout,timings):
    spec,rows,demand = regenerate(seed,prior,old,archive,source,past,saved)
    assert set(timings)==set(CASES)|{'replay'} and set(saved['cases'])==set(CASES)
    logs = past['cases']['Opposite']['Relay']['logs']
    timing(timings['replay'],[[dict(wake=h['wake'],decision=h['wake']) for h in hs] for hs in logs],logs)
    totals = Counter({'C98-'+k:v for k,v in demand.items()})
    metrics = {}
    for key in CASES:
        task = spec['cases'][key]
        records = saved['cases'][key]
        batch = list(c98.data(rows,stable(spec),key))
        metrics[key] = {}
        assert set(records)==set(timings[key])==set(ARMS)
        paid_prefix(records)
        for arm in ARMS:
            rec = records[arm]
            r = verify_case(arm,rec,spec,task,batch)
            assert r==layout['metrics'][key][arm]
            metrics[key][arm] = r
            if key=='Stay':
                assert not any(rec['events']) and not any(rec['logs']) and rec['end']==spec['start']
            timing(timings[key][arm],rec['events'],rec['logs'])
            totals.update(r['costs'])
            totals['probes']+=8192
    assert layout==dict(spec,metrics=metrics)
    return totals


def decide(layouts):
    result = {}
    for name,seeds in [('earlier',SEEDS[:12]),('later',SEEDS[12:])]:
        preserved = True
        gates = {}
        for case in CASES:
            for s in seeds:
                r = layouts[s]['metrics'][case]['Recall']
                target = layouts[s]['cases'][case]['changed']
                for j,c in enumerate(r['cells']):
                    if j not in target and (c['events'] or not c['untouched']):
                        preserved = False
                    if any(e['wake']<layouts[s]['switch'] for e in c['events']):
                        preserved = False
                if r['before']+r['outside']+r['test']['collateral']>0:
                    preserved = False
            for kind in ('returning','novel'):
                selection = [(s,j) for s in seeds for j in layouts[s]['cases'][case][kind]]
                n = len(selection)
                if not n:
                    continue
                agg = {a:Counter() for a in ARMS}
                success = false = 0
                for s,j in selection:
                    for a in ARMS:
                        c = layouts[s]['metrics'][case][a]['cells'][j]
                        agg[a].update({k:c[k] for k in ('live','first32','test','late','checking','active')})
                        if a=='Recall':
                            recalls = [e for e in c['events'] if e['restore']]
                            success += any(e['correct_use'] and e['result']==0 for e in recalls)
                            false += sum(e['result']!=0 for e in recalls)
                q = agg['Recall']
                if kind=='returning':
                    passed = (success>=n-n//10 and not q['test'] and
                        q['active']+q['checking']<=agg['Relearn']['active']//2 and
                        all(q[k]<=min(agg['Probe'][k],agg['Relearn'][k])//2 for k in ('live','first32')))
                else:
                    passed = (false<=n//4 and q['live']<=agg['Relearn']['live']*11//10 and
                        q['live']<agg['Blind']['live'] and q['test']<=n*1024//20 and q['late']<=n*512//20)
                gates[case+'-'+kind] = passed
        result[name] = dict(preserved=preserved,gates=gates)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    for key in ('base','prior','start','out'):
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
    replay={}
    for key,pin in [('summary','21ea9654cc3b85e08dfbf6c4907378ace3183ca0ed06d03264d707b6f69ae5e7'),
                    ('evidence','7be14cfac695978ac8355e73eec83255cb9d228c5983513fa342b56ab42018fc')]:
        body=(args.start/(key+'.json')).read_bytes()
        assert sha256(body).hexdigest()==pin
        replay[key]=json.loads(body)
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
            replay['summary']['layouts'][s],replay['evidence'][s],evidence[s],summary['layouts'][s],cpu[s]) for s in SEEDS]
        for s,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(s,'verified',flush=True)
    assert summary['decision']==decide(summary['layouts'])
    print('Verified C95 and C98 starts, streams, slots, recall, every update and forecast, budgets, decisions, hashes and viewer data',dict(totals))


if __name__=='__main__':
    main()
