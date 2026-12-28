"""C82 self-review from raw four-input targets and signed ballot margins."""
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

GROUPS = dict(archive=['8001','8002'],fresh=['8201','8202'])
ARMS = ('Readers','Direct','Yoked','Relay')
TASKS = dict(Adjacent=2,Opposite=4,Across=3)
PINS = {'summary':'53ec08289148424d1a40369290f093b24b7b178fe86a07d0b75cb78d8044c8ab',
        'evidence':'91869dda4b83768fa8c995706feac474d26fa431b0432817255d3ea776d3f095'}


def known_inputs(seed,item,earlier):
    old = {tuple(map(int,s[:24])) for s in item['lower']}
    for batch in item['sources'].values():
        for s in batch:
            old.add(tuple(map(int,s[:24])))
            old.add(tuple(map(int,s[24:48])))
    if seed in GROUPS['archive']:
        for episode in earlier:
            old.update(tuple(map(int,s[:24])) for s in episode)
    return old


def generate(seed,task,j,order,used,record):
    rng = Random('relay-'+seed+'-'+task+'-'+str(j))
    length = rng.randrange(1,129)
    affected = [j,(j+TASKS[task])%8]
    old = [sorted([order[k],order[(k+1)%8]]) for k in N]
    pairs = old.copy()
    for k,fresh in zip(affected,rng.sample(order[8:],k=2),strict=True):
        survivor = order[(k+1-rng.randrange(2))%8]
        pairs[k] = sorted([fresh,survivor])
    assert len(set(pairs[j]+pairs[affected[1]]))==4
    assert len(record)==1792
    rows = []
    for i,line in enumerate(record):
        x = tuple(rng.randrange(2) for _ in range(24))
        while x in used:
            x = tuple(rng.randrange(2) for _ in range(24))
        used.add(x)
        extra = [rng.randrange(2) for _ in range(16)]
        assert list(map(int,line))==list(x)+extra
        rules = old if i<length else pairs
        y = [int(x[a]!=x[b]) for a,b in rules]
        z = [sum(x[h] for h in rules[k]+rules[(k+2)%8])%2 for k in N]
        rows.append((list(x),extra,y,z))
    return dict(changes=affected,pairs=pairs,after=length),rows


def replay(log,initial,inputs):
    bank = {k:prev.Ballot() for k in check.bank_ids(initial)}
    count = 6
    majority = 0
    def state():
        k = max(bank,key=lambda h:bank[h].priority)
        return [k,bank[k].votes(),not bank[k].priority[0],int(majority>0)]
    accepted = []
    assert len(log['blocks'])==len(inputs)//128
    blocks = []
    for i,(entry,x,target) in enumerate(zip(log['trace'],inputs,log['targets'],strict=True),1):
        k,*terms = state()
        challenger = min((a for a in bank if a!=k),key=lambda a:bank[a].age)
        assert entry==[[k,challenger],*terms]
        if target!='.':
            y = int(target)
            accepted.append(x+[y])
            majority += 2*y-1
            for h in (k,challenger):
                a,b = check.PAIRS[h]
                bank[h].update(2*x[a]+x[b],y)
        if i%128:
            continue
        b = log['blocks'][i//128-1]
        assert b['state']==state() and b['digest']==prior.digest(bank)
        blocks.append((state(),len(accepted)))
        revision = b['revision']
        if i==len(inputs):
            assert revision is None
            continue
        scores = prev.ranking(accepted,0)
        assert revision['scores']==scores
        assert (revision['decision'] is None)==(i==128)
        keep = prev.relist(bank,scores['Adjusted'],'Support',revision['decision'])
        assert revision['links']==keep
        ids = check.bank_ids(keep)
        count += len(set(ids)-bank.keys())
        bank = {k:bank.get(k) or prev.Ballot() for k in ids}
        assert len(bank)==6 and revision['digest']==prior.digest(bank)
    assert log['end']==state()
    return count,blocks


def reports(missed):
    """Accept iff the set of failed edges is empty or fits one vertex on this cycle."""
    good = [True]*8
    blame = [False]*8
    for cycle in ({0,2,4,6},{1,3,5,7}):
        failed = cycle.intersection(missed)
        legal = not failed or any({k,(k+2)%8}==failed for k in cycle)
        for k in cycle:
            good[k] = legal
            blame[k] = {k,(k-2)%8}<=failed
    return good,blame


def donated(donors,k):
    options = [d[k]['targets'] for d in donors if d[k]['wake'] is not None]
    if len(options)!=1 or len(options[0])!=1024:
        return None
    return [b!='.' for b in options[0]]


def inspect(rows,spec,states,item,rec,arm,others):
    inv = [item['mapping'].index(i) for i in range(24)]
    watched = sorted({k for k in N if k in spec['changes'] or (k+2)%8 in spec['changes']})
    logs = rec['logs']
    assert len(logs)==8 and all(len(rec[k])==1280 for k in ('messages','outputs','flags','allowed'))
    wake = [None]*8
    counters = [Counter(wrong=0,missed=0,flipped=0,ties=0,accepted_wrong=0,live=0,test=0) for _ in N]
    masks = [donated(others,j) for j in N] if arm=='Yoked' else None
    stats = Counter(pre=0,live=0,late=0,test=0,other_live=0,other_test=0,refused=0,inferred=0)
    first = None
    peak = 0
    for i,(x,extra,y,z) in enumerate(rows):
        current = states[:8]
        active = {}
        for j,t in enumerate(wake):
            if t is None:
                continue
            if i<t+1024 and i<1280:
                active[j] = i-t
                ids,*rest = logs[j]['trace'][i-t]
                current[j] = [ids[0],*rest]
            else:
                current[j] = logs[j]['end']
        sent = forecasts(current,x)
        high = forecasts(states[8:],[(sent+extra)[h] for h in inv])
        errors = {j for j in N if y[j]!=sent[j]}
        missed = {j for j in N if z[j]!=high[j]}
        if i<spec['after']:
            stats['pre'] += len(errors)+len(missed)
        else:
            phase = 'live' if i<1280 else 'test'
            stats[phase] += len(missed.intersection(watched))
            stats['other_'+phase] += len(missed.difference(watched))
            if 1024<=i<1280:
                stats['late'] += len(missed.intersection(watched))
            for k in errors:
                counters[k][phase] += 1
        if i>=1280:
            continue
        good,blame = reports(missed)
        if arm=='Readers':
            good = [True]*8
        assert sent==list(map(int,rec['messages'][i])) and high==list(map(int,rec['outputs'][i]))
        assert good==list(map(int,rec['allowed'][i])) and blame==list(map(int,rec['flags'][i]))
        if first is None and len(errors)>1:
            def bits(indices):
                return ''.join(str(int(j in indices)) for j in N)
            first = dict(scene=i+1,lower=bits(errors),upper=bits(missed),
                         flags=rec['flags'][i],allowed=rec['allowed'][i])
        stats['refused'] += good.count(False)
        for j in N:
            if good[j] and blame[j]!=(j in errors):
                stats['inferred'] += 1
            if j not in active:
                if wake[j] is None and good[j] and blame[j]:
                    wake[j] = i+1
                continue
            n = active[j]
            cell = counters[j]
            cell['wrong'] += j in errors
            cell['ties'] += prev.audit.score(current[j],x+y,j)[1]
            used = True
            if arm=='Relay':
                used = good[j]
            if arm=='Yoked' and masks[j] is not None:
                used = masks[j][n]
            target = y[j] if arm=='Direct' else int(sent[j]!=blame[j])
            assert logs[j]['targets'][n]==(str(target) if used else '.')
            if used:
                cell['accepted_wrong'] += j in errors
                if target!=y[j]:
                    cell['missed' if j in errors else 'flipped'] += 1
        peak = max(peak,len(active),sum(t is not None and t<=i+1<t+1024 for t in wake))
        # New cells are allocated in sender order before older ones may be retired.
        for stop in N:
            after = sum(t is not None and t<=i+1<t+1024 for t in wake[:stop+1])
            peak = max(peak,after+sum(k>stop for k in active))
    expected = []
    made = ranks = 0
    for j,log in enumerate(logs):
        assert wake[j]==log['wake']
        sequence = []
        if wake[j]:
            inputs = [r[0] for r in rows[wake[j]:min(1280,wake[j]+1024)]]
            new,sequence = replay(log,item['initial'][j],inputs)
            made += new
            ranks += (len(inputs)-1)//128 if inputs else 0
        else:
            assert log==dict(wake=None,targets='',blocks=[],trace=[],end=states[j])
        def right(q):
            return q[1]=='0110' and tuple(spec['pairs'][j])==check.PAIRS[q[0]]
        blocks = []
        previous = 0
        for state,total in sequence:
            blocks.append(dict(pair=list(check.PAIRS[state[0]]),table=state[1],exact=right(state),
                               updates=total-previous))
            previous = total
        n = len(log['trace'])
        expected.append(dict(counters[j],wake=wake[j],attempts=n,updates=n-log['targets'].count('.'),
                             exact=right(log['end']),blocks=blocks))
    n = sum(q['attempts'] for q in expected)
    updated = sum(q['updates'] for q in expected)
    costs = dict(attempts=n,updates=updated,train=n*2,frozen=20480-n,feedback=10240,returned=20480,
                 relay=0 if arm=='Readers' else 20480,direct=n if arm=='Direct' else 0,
                 senders=24*updated,ranks=ranks,peak=6*peak,created=made)
    assert rec['costs']==costs
    return dict(stats,affected=watched,cells=expected,costs=costs,first=first)


def verify(seed,item,prior_data,saved,layout,cpu):
    if item is None:
        item = saved['fresh']
        assert 0<cpu['start']<float('inf')
    else:
        assert saved['fresh'] is None and cpu['start'] is None
    states = single.prepare(seed,item)
    assert layout['states']==states and layout['mapping']==item['mapping']
    assert layout['start']==item['records']['Ready']['costs']
    valid = []
    for i,leader in enumerate(states):
        low = i<8
        ids = item['layout'] if low else item['mapping']
        expected = {ids[i%8],ids[(i+(1 if low else 2))%8]}
        valid.append(leader is not None and set(check.PAIRS[leader[0]])==expected and leader[1]=='0110')
    assert layout['ok']==valid
    if not all(valid):
        assert seed in GROUPS['fresh'] and layout['cases']==saved['cases']==cpu['cases']=={}
        return Counter()
    wires = []
    for j in N:
        a,b = sorted([j,(j-2)%8])
        wires.append([a,b,*[(i+2)%8 if i==j else (i-2)%8 for i in (a,b)]])
    assert layout['wires']==wires
    assert set(TASKS)==set(layout['cases'])==set(saved['cases'])==set(cpu['cases'])
    used = known_inputs(seed,item,prior_data)
    counts = Counter()
    for task in TASKS:
        data = saved['cases'][task]
        assert len(data)==len(layout['cases'][task])==len(cpu['cases'][task])==8
        for i,entry in enumerate(data):
            spec,rows = generate(seed,task,i,item['layout'],used,entry['data'])
            records = entry['records']
            assert set(records)==set(cpu['cases'][task][i])==set(ARMS)
            others = [e['records']['Relay']['logs'] for h,e in enumerate(data) if h!=i]
            results = {}
            for arm,record in records.items():
                assert 0<cpu['cases'][task][i][arm]<float('inf')
                results[arm] = inspect(rows,spec,states,item,record,arm,others)
                costs = results[arm]['costs']
                counts.update(training=costs['train'],frozen=costs['frozen'],updates=costs['updates'],
                              probes=8192,flags=10240,messages=costs['returned']+costs['relay'])
            same = all(records[a][k]==records['Direct'][k] for a in ARMS for k in ('messages','outputs','logs'))
            matched = all(donated(others,j) is not None
                          for j,q in enumerate(results['Yoked']['cells']) if q['wake'] is not None)
            assert layout['cases'][task][i]==dict(spec=spec,same=same,matched=matched,stats=results)
    return counts


def sum_scores(cases,arm):
    result = Counter(peak=0)
    for case in cases:
        m = case['stats'][arm]
        for k,v in m.items():
            if type(v) is int:
                result[k] += v
        for k,v in m['costs'].items():
            if k=='peak':
                result[k] = max(v,result[k])
            else:
                result[k] += v
        for k,r in enumerate(m['cells']):
            result.update(incomplete=int(r['wake'] is not None and r['attempts']<1024),
                          missed=r['missed'],flipped=r['flipped'],ties=r['ties'])
            if k in case['spec']['changes']:
                result.update(solved=int(r['exact']),lower=r['test'],missing=int(not r['wake']),
                              changed_attempts=r['attempts'],changed_updates=r['updates'],
                              wrong=r['wrong'],accepted_wrong=r['accepted_wrong'])
            else:
                result.update(retained=int(r['exact']),other_lower=r['test'],harm=r['live'],
                              false=int(bool(r['wake'])))
    return dict(result)


def decisions(layouts):
    out = {}
    for group,seeds in GROUPS.items():
        out[group] = {}
        for task in TASKS:
            blocks = [layouts[s]['cases'].get(task,[]) for s in seeds]
            work = [r for cell in blocks for r in cell]
            n = len(work)
            if not n:
                out[group][task] = None
                continue
            k = 3 if task=='Adjacent' else 4
            active = sum(1280-r['spec']['after'] for r in work)*k
            late,test = n*k*256,n*k*512
            scores = {name:sum_scores(work,name) for name in ARMS}
            one,direct,blind,relay = (scores[key] for key in ARMS)
            def clean(a):
                return (a['solved']>=7*n/4 and a['retained']==6*n and a['late']<=late/5 and a['test']<=test/10
                        and sum(a[z] for z in ('pre','other_live','other_test','harm','other_lower',
                                               'missing','incomplete','false','missed','flipped'))==0)
            same = all(r['same'] for r in work) and relay['refused']==0
            passes = (clean(relay) and relay['inferred']==0 and
                      relay['test']<=direct['test']+test/10 and relay['late']<=direct['late']+late/10
                      and (same or task!='Across'))
            matched = all(r['matched'] for r in work)
            for cases in blocks:
                for k in ('train','updates'):
                    matched &= (sum(r['stats']['Relay']['costs'][k] for r in cases)==
                                sum(r['stats']['Yoked']['costs'][k] for r in cases))
            matched &= all(m['false']+m['missing']+m['incomplete']==0 for m in (relay,blind))
            picks = (matched and relay['missed']+relay['flipped']<blind['missed']+blind['flipped']
                     and relay['test']<blind['test'])
            better = (relay['live']+relay['other_live']<one['live']+one['other_live'] and
                      relay['test']+relay['other_test']<one['test']+one['other_test'])
            valid = n==16 and clean(direct)
            out[group][task] = dict(n=n,stats=scores,live=active,late=late,test=test,matched=matched,
                same=same,selection=picks,practical=better,reference=valid,
                verdict='inconclusive' if not valid else ('pass' if passes else 'fail'))
    return out


def prior_rows(path):
    for stem,digest in PINS.items():
        blob = (path/(stem+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        if stem=='evidence':
            data = json.loads(blob)
    return {s:[r['data'] for r in data[s]['cases'].values()] for s in GROUPS['archive']}


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','prior','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    archive = single.anchors(args.base)
    earlier = prior_rows(args.prior)
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        expected,name = line.split()
        assert name in ('evidence.json','summary.json','comparison.html','resources.json') and name not in files
        raw = (args.out/name).read_bytes()
        assert sha256(raw).hexdigest()==expected
        files[name] = json.loads(raw) if name.endswith('.json') else raw.decode()
    logs,report,cpu = [files[k+'.json'] for k in ('evidence','summary','resources')]
    embedded = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=',1)[1])[0]
    layouts = report['layouts']
    seeds = GROUPS['archive']+GROUPS['fresh']
    assert embedded==report and set(logs)==set(cpu)==set(layouts)==set(seeds)
    counts = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(verify,s,archive.get(s),earlier.get(s),logs[s],layouts[s],cpu[s]) for s in seeds]
        for seed,job in zip(seeds,jobs,strict=True):
            counts.update(job.result())
            print(seed,'verified',flush=True)
    assert report['decision']==decisions(layouts)
    print('Verified C80/C81, inputs, reports, donor masks, learning histories, answers, gates and viewer',
          dict(counts))


if __name__=='__main__':
    main()
