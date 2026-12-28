"""C112. Isolate the size of a paid history buffer on C111 requests."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

import request_input as old
from request_input import c109,c110

PINS = dict(summary='b6eb14d66296eb6e13bb53512d91e83a52c7ccb3b7f145c7f03b42ee8e95b305',
            evidence='7ed00a30bcbe3f0ca0af094ec4ccfcefe57768957e9e5fda68f1893aa740a7d7')
GROUPS = old.GROUPS
POLICIES = ('Fixed','Empty','Adaptive')
BUFFERS = ('Recent','First')
ARMS = tuple(q+b for q in POLICIES for b in BUFFERS)
SLOTS = range(37)
FIELDS = ('chosen','ties','errors','novel','whole','live','asked','guesses','reports')
COUNTS = ('exact','errors','novel','live','gains','lost','extra','ties')


def read(root):
    archive = {}
    for key,pin in PINS.items():
        raw = (root/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==pin
        archive[key] = json.loads(raw)
    return archive


def keep(paid,answers,capacity,style):
    """Record at most capacity paid row addresses and answers, in chronological order."""
    assert len(paid)==len(answers) and style in BUFFERS
    rows = []
    for i,y in zip(paid,answers,strict=True):
        if capacity and (style=='Recent' or len(rows)<capacity):
            if len(rows)==capacity:
                rows.pop(0)
            rows.append((i,int(y)))
    return rows


def fixed_offers(track):
    for row,_,_,_,_ in track['actions']:
        yield row


def counter(records,bank,width):
    loss = np.zeros(width,dtype=np.uint8)
    for row,answer in records:
        loss += bank[row]!=answer
    return loss


def learn(loss,offers,available,rankings,teacher,reply,priority):
    """Only counters from retained observations enter. Both teachers reveal row indices one by one."""
    loss = loss.copy()
    usable = available.copy()
    rows,guesses,reports = [],[],[]
    for rank in rankings:
        if teacher is None:
            _,index,_,_ = c110.screen(offers,loss,usable,rank)
        else:
            index = next(teacher)
        assert usable[index]
        guess = int(offers[index,loss.argmin()])
        answer = reply(index,guess)
        rows.append(index)
        guesses.append(str(guess))
        reports.append(str(answer))
        loss += offers[index]!=(guess==answer)
        usable[index] = False
    assert loss.min()==0 and len(rows)==len(rankings)
    return int(priority[loss.argmin()]),int((loss==0).sum()),rows,''.join(guesses),''.join(reports)


def decision(seed,layout,case,record,g,row):
    """Recreate only the requested trajectory and use fresh reports on post-switch paid offers."""
    start = process_time()
    switch = row['switch']
    assert 0<=switch<=4
    path = row['Search']
    prefix = old.recover(record['prefix']['Search'],g)
    seen,y = old.paid_rows(prefix,path['actions'][:switch])
    raw = np.array([list(map(int,x)) for x in record['raw']],dtype=np.uint8)
    keys = c109.input_keys(raw,layout['pairs'])
    hidden = c109.apply(keys,layout['hidden'])
    a,b = case['pair']
    truth = c109.GATES[2*hidden[:,a]+hidden[:,b],g]
    assert np.array_equal(truth[seen],y)
    patterns = c109.raw_code(raw,case['quartet'])
    strict = ~np.isin(patterns,patterns[:64])
    assert int(strict.sum())==case['novel']
    matrix = np.stack([c109.predictions('Scratch',x) for x in keys[:,case['wires']]])
    priority = old.Random(f'Scratch-{seed}-{a}-{b}').sample(range(3584),3584)
    assert c109.digest(priority)==record['logs']['Scratch']['priority']
    order = np.array(priority)
    # Cache candidate predictions in the simulator. Count historical evaluations separately per reader.
    bank = matrix[:64,order].copy(order='C')
    bank.flags.writeable = False
    offers = bank[32:].copy()
    available = np.ones(32,dtype=bool)
    for v in seen[32:]:
        available[v-32] = False
        offers[v-32] = 0
    rankings = np.array(record['rankings'][switch:])
    controls = row['results']
    baseline = path['live']+old.errors(path['actions'][:switch])
    contracts = dict(Fixed=row['bought'][str(switch)],Empty=row['fresh'])
    curves = {m:[] for m in ARMS}
    ready = process_time()
    for k in SLOTS:
        for style in BUFFERS:
            records = keep(seen,y,k,style)
            loss = counter(records,bank,len(order))
            for kind in POLICIES:
                teacher = None if kind=='Adaptive' else fixed_offers(contracts[kind])
                choice,ties,bought,guesses,replies = learn(loss,offers,available,rankings,teacher,
                                                         c110.oracle(truth[32:64]),order)
                wrong = matrix[:,choice]!=truth
                result = [choice,ties,int(wrong[64:].sum()),int(wrong[strict].sum()),int(wrong.sum()),
                          baseline+replies.count('0'),bought,guesses,replies]
                assert all(not wrong[i] for i,_ in records)
                assert all(not wrong[32+i] for i in bought)
                if (kind!='Empty' and k>=len(seen)) or (kind!='Fixed' and not k):
                    name = 'Request' if k else 'Fresh'
                    check = controls[name]
                    actions = contracts['Fixed' if k else 'Empty']['actions']
                    assert result[:6]==[check[0],*check[2:7]]
                    assert bought==[v[0] for v in actions]
                    assert guesses==''.join(str(v[3]) for v in actions)
                    assert replies==''.join(str(v[4]) for v in actions)
                curves[kind+style].append(result)
    evidence = dict(indices=seen,answers=c109.atom(y),priority=c109.digest(priority),
                    rankings=rankings.tolist(),before=baseline)
    task = dict(seed=seed,pair=case['pair'],gate=g,switch=switch,novel=case['novel'],
                stay=controls['Stay'],full=controls['Request'],empty=controls['Fresh'],
                curves=curves)
    return task,evidence,dict(prepare=ready-start,fit=process_time()-ready)


def extract(summary,records):
    tasks = []
    frozen = {}
    for group,keys in GROUPS.items():
        unchanged = Counter()
        times = Counter()
        for seed in map(str,keys):
            layout = summary['layouts'][seed]
            assert layout['before']==layout['after']
            for case,record in zip(layout['cases'],records[seed]['cases'],strict=True):
                for g,r in enumerate(case['trials']):
                    t = r['switch']
                    assert t==old.trigger(r['Search']['states'])
                    times[min(t,4)+32] += 1
                    if t==5:
                        a = r['results']['Stay']
                        assert a==r['results']['Request']==r['results']['Fresh']
                        unchanged.update(tasks=1,errors=a[3],exact=int(a[5]==0),live=a[6],
                                         novel=a[4],unseen=case['novel'],silent=int(not r['possible']))
                    else:
                        assert not r['possible']
                        tasks.append((seed,layout,case,record,g,r))
        frozen[group] = dict(unchanged=unchanged,lengths={str(k):v for k,v in times.items()})
    return tasks,frozen


def profile(tasks):
    n = len(tasks)
    refs = {m:dict(exact=sum(v[m][5]==0 for v in tasks),errors=sum(v[m][3] for v in tasks),
                   live=sum(v[m][6] for v in tasks),novel=sum(v[m][4] for v in tasks)) for m in ('stay','full','empty')}
    ref = np.array([r['full'][5] for r in tasks])
    curves = {}
    for arm in ARMS:
        z = np.array([[v[:6] for v in q['curves'][arm]] for q in tasks])
        correct = z[:,:,4]==0
        target = ref[:,None]==0
        counts = np.stack([correct.sum(axis=0),z[:,:,2].sum(axis=0),z[:,:,3].sum(axis=0),z[:,:,5].sum(axis=0),
                           correct.sum(axis=0),(target&~correct).sum(axis=0),(correct&~target).sum(axis=0),
                           (z[:,:,1]>1).sum(axis=0)],axis=1)
        curves[arm] = counts.tolist()
    assert refs['stay']['exact']==0 and n>0
    return dict(n=n,unseen=sum(r['novel'] for r in tasks),refs=refs,curves=curves)


def enough(row,counts,strict):
    full,stay = row['refs']['full'],row['refs']['stay']
    if strict:
        return not counts[5] and counts[1]<=full['errors']
    return (10*(counts[0]-stay['exact'])>=9*(full['exact']-stay['exact']) and
            10*(stay['errors']-counts[1])>=9*(stay['errors']-full['errors']))


def thresholds(rows):
    result = {}
    for arm in ARMS:
        answer = []
        for strict in (False,True):
            failed = [k for k in SLOTS if not all(enough(row,row['curves'][arm][k],strict) for row in rows)]
            minimum = 1+max(failed,default=-1)
            answer.append(minimum if minimum<=36 else None)
        result[arm] = answer
    return result


def summarize(tasks,frozen):
    groups,by_layout,deleted = {},{},{}
    for name,seeds in GROUPS.items():
        members = [r for r in tasks if int(r['seed']) in seeds]
        panel = profile(members)
        counts = frozen[name]['lengths']
        costs = []
        for k in SLOTS:
            reads = sum(min(k,r['switch']+32) for r in members)
            first = sum(min(k,int(age))*v for age,v in counts.items())
            recent = sum(int(age)*v for age,v in counts.items()) if k else 0
            costs.append([reads,first,recent])
        groups[name] = dict(**panel,**frozen[name],costs=costs,limits=thresholds([panel]))
        for seed in sorted({r['seed'] for r in members}):
            by_layout[seed] = profile([r for r in members if r['seed']==seed])
    for seed in by_layout:
        deleted[seed] = thresholds([profile([r for r in tasks if r['seed']!=seed and int(r['seed']) in keys])
                                    for keys in GROUPS.values()])
    limits = thresholds(groups.values())
    def better(a,b):
        return all(limits[q+a][0] is not None and (limits[q+b][0] is None or limits[q+a][0]<limits[q+b][0])
                   for q in ('Fixed','Adaptive'))
    verdict = 'Recent' if better('Recent','First') else 'First' if better('First','Recent') else 'Neither'
    return dict(groups=groups,by_layout=by_layout,deleted=deleted,limits=limits,verdict=verdict)


def apply(job):
    return decision(*job)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=2)
    args = cli.parse_args()
    assert 1<=args.jobs<=2
    if args.out.exists():
        raise FileExistsError(args.out)
    base = read(args.base)
    digest = c109.digest(base['summary']['layouts'])
    jobs,frozen = extract(base['summary'],base['evidence'])
    assert len(jobs)==228
    tasks,logs,times = [],[],[]
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,(task,log,cpu) in enumerate(pool.map(apply,jobs),1):
            tasks.append(task)
            logs.append(log)
            times.append(cpu)
            if i%38==0:
                print(i,'of',len(jobs),'requests')
    assert c109.digest(base['summary']['layouts'])==digest
    summary = dict(arms=ARMS,fields=FIELDS,counts=COUNTS,tasks=tasks,prior=digest,**summarize(tasks,frozen))
    blob = c109.encode(summary)
    page = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@',blob)
    args.out.mkdir(parents=True)
    hashes = []
    for name,body in [('summary.json',blob),('evidence.json',c109.encode(logs)),
                      ('resources.json',c109.encode(times)),('comparison.html',page)]:
        buf = (body+'\n').encode()
        hashes.append(f'{sha256(buf).hexdigest()}  {name}\n')
        (args.out/name).write_bytes(buf)
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('Thresholds',summary['limits'],summary['verdict'])


if __name__=='__main__':
    main()
