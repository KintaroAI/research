"""C104 self-review. Reconstruct each local practice opening and replay all costs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

from check_rule_return import (bits,state_bit,classify,SEEDS,N,PAIRS,Histogram,pattern,c89,
                               forecasts,c95,c98,COUNT,timing,stable)

CASES = ('Mixed','Fresh','Novel','Return','Stay')
ARMS = ('Recall','CheckA','CheckB','Blind','BlindB')
FOCAL = ('CheckA','CheckB','BlindB')


def controls(folder):
    source = {}
    for key,pin in [('summary','71a3f9348f87c44a169a6c94a559058b4202d5f5713c1cb8c199f2af1aca414b'),
                    ('evidence','c0e2ef6b3167cee47ede9c3d0a22156988ab5fb794b4ac61bcb5690837c33c61')]:
        raw = (folder/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==pin
        source[key] = json.loads(raw)
    return source['summary']['layouts'],source['evidence']


def regenerate(seed,old,archive,observed):
    # C100 already verifies provenance back to the original C80 graph.
    slots = old['mapping']
    for i,state in enumerate(old['top']):
        assert state[1]=='0110' and set(PAIRS[state[0]])=={slots[i],slots[(i+2)%8]}
    assert old['switch'] in range(2,130) and len(archive['rows'])==1792
    for j,q in enumerate(old['start']):
        assert classify(q,old['cases']['Stay'],old['gauge'],j)==0
        if old['slots'][j] is not None:
            assert classify(old['slots'][j],old['cases']['Return'],old['gauge'],j)==0
    tests = {s[:24] for s in archive['rows'][COUNT:]}
    assert len(tests)==512
    rng = Random('fixed-start-'+seed)
    attempts = 0
    while True:
        attempts += 1
        x = list(map(int,archive['rows'][0][:24]))
        fresh = []
        for _ in range(COUNT):
            flipped = set(rng.sample(list(range(24)),k=4))
            x = [int(bool(v)!=(i in flipped)) for i,v in enumerate(x)]
            fresh.append(bits(x)+bits(rng.randrange(2) for _ in range(16)))
        if tests.isdisjoint(item[:24] for item in fresh):
            break
    assert fresh==observed['fresh']
    return dict(old,cases=dict(old['cases'],Fresh=old['cases']['Mixed']),metrics={},draws=attempts)


# Extend the C100 sender audit with a local ID captured before verification.
def verify_sender(j,arm,rec,spec,task,rows,live,counts,moves):
    """Use a cycle's reports and reconstruct C98 histograms on each actual restart."""
    log = rec['logs'][j]
    initial = spec['start'][j]
    state = initial
    slot = spec['slots'][j]
    saved = None
    origins = []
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
                restore = arm.startswith('Blind') or e['matches']==4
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
                    if arm!='Recall':
                        saved = state[0] if arm.endswith('B') else slot[0]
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
            slot = state
            h = log[cursor]
            cursor += 1
            origins.append(state[0] if saved is None else saved)
            saved = None
            opened = list(PAIRS[origins[-1]])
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
    assert rec['origins'][j]==origins and saved==rec['reserved'][j]
    assert trials==rec['events'][j] and slot==rec['slots'][j]
    correct = classify(state,task,spec['gauge'],j)==0
    return dict(events=events,lessons=lessons,active=sum(e['attempts'] for e in lessons),
       checking=sum(e['paid'] for e in events),accepted=sum(e['accepted'] for e in events),untouched=state==initial,
       identity=list(PAIRS[state[0]])==task['pairs'][j],correct=correct,
       released=release+1-spec['switch'] if release and correct else None)


def verify_case(policies,rec,spec,task,rows):
    assert len(rec['reserved'])==len(rec['origins'])==8
    assert len(rows)==1792 and len(rec['end'])==len(rec['logs'])==len(rec['events'])==len(rec['slots'])==8
    assert all(len(rec[k])==COUNT for k in ['reports','upper','sent'])
    live=[[] for _ in range(COUNT)]
    moves={}
    counts = Counter()
    cells = [verify_sender(j,policies[j],rec,spec,task,rows,live,counts,moves) for j in N]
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
        if j in task['novel']:
            first = rec['logs'][j][0]
            start,end = first['wake'],first['stop'] or COUNT
            assert start+128<=end
            c['phase'] = dict(origin=list(PAIRS[rec['origins'][j][0]]),initial=first['initial'],
                anchor=first['anchor'],opened=start,stop=first['stop'],before=sum(t<=start for t in times),
                early=sum(start<t<=start+128 for t in times),rest=sum(start+128<t<=end for t in times),
                after=sum(t>end for t in times))
    return dict(cells=cells,test=test,costs=costs,before=len(prior),outside=len(losses-prior-failed))


def policy(arm):
    if '@' not in arm:
        return [arm]*8
    option,selected = arm.split('@')
    background = 'Blind' if option=='BlindB' else 'Recall'
    return [option if i==int(selected) else background for i in N]


def cross(case,records,task):
    """Check both the focal contrasts and the full network deployments."""
    def equal_through(x,y,last):
        for field in ('upper','sent','reports'):
            assert records[x][field][:last]==records[y][field][:last]

    if not task['novel']:
        for name,h in records.items():
            assert not any(h['logs'])
            equal_through('Recall',name,COUNT)
        return
    for j in task['novel']:
        def opening(method):
            return records[method]['logs'][j][0]

        def controlled(name):
            return f'{name}@{j}' if case=='Novel' and name in FOCAL else name

        for option in FOCAL:
            ref = 'Blind' if option=='BlindB' else 'Recall'
            name = controlled(option)
            a,b = opening(ref),opening(name)
            equal_through(ref,name,a['wake'])
            assert b['wake']==a['wake'] and b['anchor']==a['anchor']
            assert records[ref]['events'][j][0]==records[name]['events'][j][0]
            if a['initial']==b['initial']:
                assert a==b
                equal_through(name,ref,COUNT)
            if case=='Novel':
                # A different opening time of the deployed policy can only
                # follow an earlier difference in another sender's forecasts.
                deployed = opening(option)
                if b['wake']==deployed['wake']:
                    assert b==deployed
                else:
                    early = min(b['wake'],deployed['wake'])
                    assert any(records[option]['sent'][t][i]!=records[name]['sent'][t][i]
                               for t in range(early) for i in N if i!=j)
        for checked,blind in [('CheckA','Blind'),('CheckB','BlindB')]:
            assert opening(controlled(checked))['initial']==opening(controlled(blind))['initial']
        if case=='Novel':
            continue
        k, = task['returning']
        event = records['Recall']['events'][j][0]
        for name,h in records.items():
            assert h['events'][k][0]['restore'] and not h['logs'][k]
            equal_through('Recall',name,event['decision'])
            trial = h['events'][j][0]
            assert all(trial[key]==event[key] for key in ('checks','wake','slot','decision'))
            if event['restore'] or name in ('Blind','BlindB'):
                assert opening(name)['wake']>event['decision']
            else:
                assert opening(name)['wake']==event['decision']
        equal_through('Recall','CheckA' if event['restore'] else 'CheckB',COUNT)
        if event['restore']:
            equal_through('CheckA','Blind',COUNT)
            equal_through('CheckB','BlindB',COUNT)


def verify(seed,old,past,report,record,times):
    spec = regenerate(seed,old,past,record)
    assert set(times)==set(record['cases'])==set(CASES)
    totals = Counter()
    for case in CASES:
        rows = list(past['rows'])
        if case=='Fresh':
            rows[:COUNT] = record['fresh']
        rows = [(list(map(int,s[:24])),list(map(int,s[24:]))) for s in rows]
        batch = list(c98.data(rows,stable(spec),case))
        task = spec['cases'][case]
        runs = record['cases'][case]
        expected = set(ARMS)
        if case=='Novel':
            expected.update(f'{a}@{j}' for j in task['changed'] for a in FOCAL)
        assert set(runs)==set(times[case])==expected
        spec['metrics'][case] = {}
        for name,rec in runs.items():
            measured = verify_case(policy(name),rec,spec,task,batch)
            assert measured==report['metrics'][case][name]
            spec['metrics'][case][name] = measured
            if case!='Fresh' and name in ('Recall','Blind'):
                assert all(rec[k]==v for k,v in past['cases'][case][name].items())
            costs = measured['costs']
            totals.update({k:v for k,v in costs.items() if k!='peak'})
            totals['peak'] = max(totals['peak'],costs['peak'])
            totals['probes'] += 8192
            timing(times[case][name],rec['events'],rec['logs'])
        cross(case,runs,task)
    assert spec==report
    return totals


def judge(layouts):
    table = {}
    votes = []
    signs = dict(inputs=[],timing=[])
    for case in ('Mixed','Fresh'):
        table[case] = {}
        for group,ids in [('earlier',SEEDS[:12]),('later',SEEDS[12:])]:
            rows = [layouts[i] for i in ids]
            adjusted = Counter()
            differences = {name:[0]*4 for name in ('early','late','atA','atB')}
            matched = 0
            for row in rows:
                j, = row['cases'][case]['novel']
                m = row['metrics'][case]
                c = {k:v['cells'][j] for k,v in m.items()}
                adjusted['gap'] += c['Recall']['live']-c['Blind']['live']
                if c['Recall']['events'][0]['restore']:
                    assert c['Recall']['live']==c['Blind']['live']
                    continue
                matched += 1
                for label,x,y in [('early','CheckA','CheckB'),('late','Blind','BlindB'),
                                  ('atA','Blind','CheckA'),('atB','BlindB','CheckB')]:
                    for k,sign in [(x,-1),(y,1)]:
                        v = c[k]
                        for i,value in enumerate([v['live'],v['late'],v['test'],m[k]['outside']+m[k]['test']['collateral']]):
                            differences[label][i] += sign*value
            gap = adjusted['gap']
            assert gap==differences['early'][0]+differences['atA'][0]==differences['late'][0]+differences['atB'][0]
            table[case][group] = dict(n=matched,gap=gap,contrasts=differences)
            for label,duo in [('inputs',('early','late')),('timing',('atA','atB'))]:
                for key in duo:
                    v = differences[key]
                    signs[label].append(1 if matched and v[0]>0 and min(v)>=0 else
                                        -1 if matched and v[0]<0 and max(v)<=0 else 0)
                    if case=='Mixed' and gap>0 and 2*v[0]>gap:
                        votes.append(label)
    table['dominant'] = votes[0] if len(votes)==4 and len(set(votes))==1 else 'mixed'
    for dimension,left,right in [('inputs','A','B'),('timing','blind','checked')]:
        values = set(signs[dimension])
        table[dimension] = left if values=={1} else right if values=={-1} else 'neither'
    return table


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    prior,past = controls(args.control)
    result = {}
    for entry in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = entry.split()
        assert name in ('summary.json','comparison.html','resources.json','evidence.json') and name not in result
        body = (args.out/name).read_bytes()
        assert sha256(body).hexdigest()==digest
        result[name] = json.loads(body) if name.endswith('.json') else body.decode()
    summary,html = result['summary.json'],result['comparison.html']
    evidence,cpu = result['evidence.json'],result['resources.json']
    assert set(evidence)==set(cpu)==set(summary['layouts'])==set(SEEDS)
    assert summary==json.JSONDecoder().raw_decode(html.split('const DATA=',1)[1])[0]
    text = json.JSONDecoder().raw_decode(html.split('const REPORTS=',1)[1])[0]
    assert text=={s:{k:{a:''.join(r['reports']) for a,r in methods.items()}
                    for k,methods in item['cases'].items()} for s,item in evidence.items()}
    totals = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(verify,s,prior[s],past[s],summary['layouts'][s],evidence[s],cpu[s]) for s in SEEDS]
        for seed,job in zip(SEEDS,jobs,strict=True):
            result = job.result()
            totals['peak'] = max(totals['peak'],result.pop('peak'))
            totals.update(result)
            print(seed,'verified',flush=True)
    assert summary['decision']==judge(summary['layouts'])
    print('Verified C100 replays, walks, causal controls, openings, every forecast, update, cost and gate',dict(totals))


if __name__=='__main__':
    main()
