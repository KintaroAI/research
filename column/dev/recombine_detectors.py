"""C109. Choose a pair of frozen detectors using new correctness reports only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

PRIOR = dict(summary='f4ec01aa3d2b904a944d9df9ab75f1154e4b6e78b1e0abc97c17a2c1f8a835da',
             evidence='fa4cd79cc537f28673455175f38da366a7264749780ac44fb658850bc5675066')
GROUPS = dict(earlier=list(range(10101,10125))+list(range(10501,10525)),later=list(range(10701,10749)))
TIMES = (8,16,32,64)
ARMS = ('Search','Shuffled','Told','Scratch','Quartet','Direct')
MESSAGES = ARMS[:3]
SIZES = dict(Search=224,Shuffled=224,Told=8,Scratch=3584,Quartet=384,Direct=0)
FIELDS = ('chosen','reverse','ties','loss','live','errors','unseen','novel_errors','whole','route','possible',
          'rev_errors','rev_novel','rev_whole','active','missed','excess','outside')
PAIRS = list(combinations(range(8),2))
PARTS = ((0,1,2,3),(0,2,1,3),(0,3,1,2))
LEFT,RIGHT = np.array(PAIRS).T
# The eight signed indicators are used only as a gate family. The gate index is never a learner input.
GATES = np.array([[(x==g//2)^(g%2) for g in range(8)] for x in range(4)],dtype=np.uint8)
COMPOSE = np.array([[GATES[2*int(x//4==i)+int(x%4==j),g] for i in range(4) for j in range(4)
                     for g in range(8)] for x in range(16)],dtype=np.uint8)
QUARTETS = np.array([[int(''.join(f'{x:04b}'[j] for j in route),2) for route in PARTS]
                      for x in range(16)],dtype=np.uint8)


def encode(data):
    return json.dumps(data,separators=(',',':'),sort_keys=True)


def digest(data):
    return sha256(encode(data).encode()).hexdigest()


def pinned(base):
    data = {}
    for name,expected in PRIOR.items():
        raw = (base/(name+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==expected
        data[name] = json.loads(raw)
    return data


def raw_code(x,positions):
    return x[:,positions] @ np.array([8,4,2,1],dtype=np.uint8)


def input_keys(x,pairs):
    a,b = np.array(pairs).T
    return 2*x[:,a]+x[:,b]


def apply(keys,tables):
    bits = np.array([list(map(int,row)) for row in tables],dtype=np.uint8)
    return bits[np.arange(len(bits)),keys]


def by_route(values,routes):
    a,b = np.array(routes).T
    return 2*values[:,a]+values[:,b]


def atom(row):
    return ''.join(map(str,row))


def retention(layout,frozen,upper,prior_raw):
    """Evaluate the old functions on every assignment and the original recipient probes."""
    wires = layout['wires']
    contract = layout['stats']['Last']
    ring = [p[0] for p in wires['pairs']]
    x = np.zeros((256,24),dtype=np.uint8)
    x[:,ring] = np.array([list(map(int,f'{k:08b}')) for k in range(256)])
    all_rows = np.vstack([x,np.array([list(map(int,z)) for z in prior_raw[1024:1536]],dtype=np.uint8)])
    keys = input_keys(all_rows,wires['pairs'])
    low = apply(keys,frozen)
    old = apply(by_route(low,wires['routes']),upper)
    target_low = apply(keys,layout['secret']['lower'])
    truth = apply(by_route(target_low,wires['routes']),layout['secret']['gates'])
    lower_hits = ((low[:256]!=target_low[:256]).sum(axis=0)%256==0)
    high_hits = np.all(old[:256]==truth[:256],axis=0)
    assert lower_hits.tolist()==[bool(v['right']) for v in contract['senders']]
    assert high_hits.tolist()==[bool(v['functional']) for v in contract['readers']]
    assert (old[256:]!=truth[256:]).sum(axis=0).tolist()==[v['errors'] for v in contract['readers']]
    return dict(tables=digest([frozen,upper]),forecasts=sha256(low.tobytes()+old.tobytes()).hexdigest(),
                lower=int(lower_hits.sum()),upper=int(high_hits.sum()),errors=int((old[256:]!=truth[256:]).sum()))


def eligible(wires):
    existing = {tuple(sorted(v)) for v in wires['routes']}
    prior = {frozenset(v) for v in wires['quartets']}
    pairs = []
    for a,b in PAIRS:
        quartet = frozenset(wires['pairs'][a]+wires['pairs'][b])
        if (a,b) not in existing and len(quartet)==4:
            assert quartet not in prior
            pairs.append((a,b))
    assert len(pairs)==12
    return pairs


def unrelated(seed):
    rng = Random(f'derange-{seed}')
    while True:
        order = rng.sample(range(8),8)
        if all(i!=j for i,j in enumerate(order)):
            return order


def task(seed,pair,wires,forbidden):
    u,v = pair
    key = f'{seed}-{u}-{v}'
    ring = [p[0] for p in wires['pairs']]
    order = Random('display-'+key).sample(range(8),8)
    quartet = Random('support-'+key).sample(wires['pairs'][u]+wires['pairs'][v],4)
    target = tuple(sorted((order.index(u),order.index(v))))
    draw = Random('order-'+key).sample(range(256),256)
    rng = Random('fill-'+key)
    rows = []
    for index in draw:
        while True:
            x = [rng.randrange(2) for _ in range(24)]
            for j,q in enumerate(ring):
                x[q] = (index>>(7-j))&1
            code = atom(x)
            if code not in forbidden:
                forbidden.add(code)
                rows.append(code)
                break
    priorities = {}
    for name in ('Search','Scratch','Quartet'):
        n = SIZES[name]
        priorities[name] = Random(name+'-'+key).sample(range(n),n)
    priorities['Shuffled'] = priorities['Search']
    priorities['Told'] = [h%8 for h in priorities['Search'] if h//8==PAIRS.index(target)]
    priorities['Direct'] = []
    scene = dict(pair=list(pair),wires=order,target=list(target),quartet=quartet,order=draw)
    return scene,rows,priorities


def feedback(current,labels):
    """Eight independent gate trials share unlabeled inputs and predict before their reports."""
    used = False
    def reply(guess):
        nonlocal used
        assert not used and guess.shape==(8,) and np.all((guess==0)|(guess==1))
        used = True
        return (guess==labels).astype(np.uint8)
    yield current,reply
    assert used


def stream(inputs,y):
    for x,labels in zip(inputs[:64],y[:64],strict=True):
        yield from feedback(x,labels)


def predictions(name,x):
    """All columns are from this scene only. A different counter row fits each new gate."""
    if name=='Told':
        return GATES[2*x[0]+x[1]]
    if name in ('Search','Shuffled'):
        return GATES[2*x[LEFT]+x[RIGHT]].reshape(-1)
    if name=='Scratch':
        return COMPOSE[4*x[LEFT]+x[RIGHT]].reshape(-1)
    assert name=='Quartet'
    return COMPOSE[QUARTETS[x]].reshape(-1)


def train(name,feed,priority):
    """One minimum before every report. No old wiring, target identity or held data here."""
    guesses,reports,saved = [],[],[]
    direct = name=='Direct'
    if direct:
        counts = np.zeros(8,dtype=np.uint8)
        table = np.zeros((16,8),dtype=np.uint8)
        seen = np.zeros(16,dtype=bool)
    else:
        priority = np.asarray(priority)
        assert priority.shape==(SIZES[name],)
        loss = np.zeros((8,SIZES[name]),dtype=np.uint8)
    for t,(x,reply) in enumerate(feed,1):
        if direct:
            guess = table[x].copy() if seen[x] else (counts*2>t-1).astype(np.uint8)
        else:
            votes = predictions(name,x)[priority]
            guess = votes[loss.argmin(axis=1)]
        reported = reply(guess)
        guesses.append(guess)
        reports.append(reported)
        y = (guess==reported).astype(np.uint8)
        if direct:
            if seen[x]:
                assert np.array_equal(table[x],y)
            table[x],seen[x] = y,True
            counts += y
        else:
            loss += votes!=y[:,None]
        if t in TIMES:
            if direct:
                learned = np.where(seen[:,None],table,counts*2>t)
                selected = [int(atom(row),2) for row in learned.T]
                saved.append([[h,h,1,0] for h in selected])
            else:
                best = loss.min(axis=1)
                chosen = priority[loss.argmin(axis=1)]
                reverse = priority[-1-loss[:,::-1].argmin(axis=1)]
                ties = (loss==best[:,None]).sum(axis=1)
                saved.append(np.stack([chosen,reverse,ties,best],axis=1).tolist())
    assert t==64
    return saved,dict(guesses=list(map(atom,np.array(guesses).T)),reports=list(map(atom,np.array(reports).T)))


def intended(name,choice,scene,pairs):
    if name=='Direct':
        return -1
    if name=='Told':
        return 1
    if name=='Quartet':
        q = scene['quartet']
        pattern = PARTS[choice//128]
        left = {q[k] for k in pattern[:2]}
        return int(any(left==set(pairs[h]) for h in scene['pair']))
    pos = PAIRS[choice//(128 if name=='Scratch' else 8)]
    return int(list(pos)==scene['target'])


def interventions(name,h,scene,observations,hidden,g):
    """Count ideal vs observed changes on each message, over the whole input domain."""
    route,gate = divmod(h,8)
    a,b = (0,1) if name=='Told' else PAIRS[route]
    actual = scene['pair']
    ids = scene['target'] if name=='Told' else range(8)
    chosen = [scene['wires'][ids[j]] for j in (a,b)]
    pair_key = 2*observations[:,a]+observations[:,b]
    real_key = 2*hidden[:,actual[0]]+hidden[:,actual[1]]
    desired = [real_key//2==g//4,real_key%2==(g//2)%2]
    active = sum(int(x.sum()) for x in desired)
    hit = extra = outside = 0
    for left,j in enumerate(chosen):
        modified = pair_key ^ (2 if left==0 else 1)
        observed = GATES[pair_key,gate]!=GATES[modified,gate]
        if j in actual:
            expected = desired[1-actual.index(j)]
            hit += int((observed&expected).sum())
        else:
            outside += int(observed.sum())
        extra += int(observed.sum())
    return [active,active-hit,extra-hit,outside]


def frozen_score(name,scene,pairs,observed,y,hidden,q,trained):
    saved,log = trained
    direct = name=='Direct'
    if direct:
        available = np.ones(8,dtype=bool)
    else:
        matrix = np.stack([predictions(name,x) for x in observed])
        available = np.array([np.any(np.all(matrix==v[:,None],axis=0)) for v in y.T])
    results = []
    for t,choices in zip(TIMES,saved,strict=True):
        novel = ~np.isin(q,q[:t])
        assert not np.any(novel[:t])
        nth = []
        for g,(h,rev,tied,loss) in enumerate(choices):
            def guess(choice):
                if direct:
                    return np.array(list(map(int,f'{choice:016b}')),dtype=np.uint8)[q]
                return matrix[:,choice]
            wrong = guess(h)!=y[:,g]
            other = guess(rev)!=y[:,g]
            assert wrong[:t].sum()==other[:t].sum()==loss
            correct = intended(name,h,scene,pairs)
            change = [0]*4
            if name in MESSAGES and t>=32:
                change = interventions(name,h,scene,observed,hidden,g)
            nth.append([h,rev,tied,loss,log['reports'][g][:t].count('0'),int(wrong[t:].sum()),int(novel.sum()),
                        int(wrong[novel].sum()),int(wrong.sum()),correct,int(available[g]),int(other[t:].sum()),
                        int(other[novel].sum()),int(other.sum()),*change])
        results.append(nth)
    return results


def run_pair(seed,pair,wires,hidden,frozen,shuffled,forbidden):
    scene,raw,orders = task(seed,pair,wires,forbidden)
    x = np.array([list(map(int,v)) for v in raw],dtype=np.uint8)
    keys = input_keys(x,wires['pairs'])
    target = apply(keys,hidden)
    labels = GATES[2*target[:,pair[0]]+target[:,pair[1]]]
    scene['rare'] = [int((v!=g%2).sum()//16) for g,v in enumerate(labels.T)]
    scene['correct'] = sum(frozen[j]==hidden[j] or frozen[j]==hidden[j].translate(str.maketrans('01','10'))
                           for j in pair)
    q = raw_code(x,scene['quartet'])
    assert (np.bincount(q)==16).all() and sorted(scene['rare'])==[1,1,3,3,3,3,9,9]
    logs,times,results = {},{},{}
    for name in ARMS:
        start = process_time()
        if name=='Told':
            senders = [scene['wires'][j] for j in scene['target']]
            observed = apply(keys[:,senders],[frozen[j] for j in senders])
        elif name in MESSAGES:
            observed = apply(keys,frozen if name=='Search' else shuffled)[:,scene['wires']]
        elif name=='Scratch':
            observed = keys[:,scene['wires']]
        else:
            observed = q
        prep = process_time()-start
        start = process_time()
        fit = train(name,stream(observed,labels),orders[name])
        elapsed = process_time()-start
        start = process_time()
        results[name] = frozen_score(name,scene,wires['pairs'],observed,labels,target,q,fit)
        times[name] = dict(training=elapsed,prepare=prep,scoring=process_time()-start)
        logs[name] = dict(**fit[1],priority=digest(orders[name]))
    return dict(**scene,results=results),dict(raw=raw,logs=logs),times


def run_layout(job):
    seed,layout,raw = job
    wires = layout['wires']
    frozen = tuple(q['table'] for q in layout['stats']['Last']['senders'])
    upper = tuple(q['table'] for q in layout['stats']['Last']['readers'])
    index = unrelated(seed)
    shuffled = tuple(frozen[i] for i in index)
    before = retention(layout,frozen,upper,raw)
    forbidden = set(raw)
    cases,logs,cpu = [],[],[]
    for pair in eligible(wires):
        case,record,times = run_pair(seed,pair,wires,layout['secret']['lower'],frozen,shuffled,forbidden)
        cases.append(case)
        logs.append(record)
        cpu.append(times)
    after = retention(layout,frozen,upper,raw)
    assert before==after and len(forbidden)==len(set(raw))+12*256
    return seed,dict(pairs=wires['pairs'],routes=wires['routes'],hidden=layout['secret']['lower'],
                     frozen=list(frozen),upper=list(upper),index=index,before=before,after=after,cases=cases),logs,cpu


def row_metrics(v,t):
    h,r,ties,loss,live,held,unseen,novel,whole,route,valid,rev,rnew,rall,active,miss,extra,out = v
    return dict(tasks=1,tests=256-t,live=live,errors=held,unseen=unseen,novel=novel,whole=whole,
                exact=int(whole==0),intended=int(route==1),alternative=int(route==0 and whole==0),
                possible=valid,conflicts=loss,inconsistent=int(loss>0),ties=int(ties>1),solutions=ties,
                reverse=rev,reverse_novel=rnew,reverse_exact=int(rall==0),active=active,missed=miss,
                excess=extra,outside=out)


def totals():
    return {m:{str(t):Counter() for t in TIMES} for m in ARMS}


def compare(rows,rival,t):
    margins = []
    for scores in rows:
        ours,other = scores['Search'][t],scores[rival][t]
        margins.append([ours['exact']-other['exact'],other['errors']-ours['errors']])
    counts = []
    for values in zip(*margins,strict=True):
        diff = sum(values)
        counts.append(dict(gain=diff,wins=sum(v>0 for v in values),losses=sum(v<0 for v in values),
                           omit=diff>max(values)))
    return dict(exact=counts[0],errors=counts[1],win=all(q['gain']>0 for q in counts),
                stable=all(q['omit'] for q in counts))


def summarize(layouts,records,old_rows):
    groups,paired,strata = {},{},{}
    for name,seeds in GROUPS.items():
        grand = totals()
        parts = {v:totals() for v in ('rare1','rare3','rare9','intact','damaged')}
        rows = []
        for seed in seeds:
            batch = totals()
            for case in layouts[str(seed)]['cases']:
                status = 'intact' if case['correct']==2 else 'damaged'
                for m in ARMS:
                    for t,values in zip(TIMES,case['results'][m],strict=True):
                        for g,v in enumerate(values):
                            score = row_metrics(v,t)
                            for accumulator in (batch,parts[status],parts['rare'+str(case['rare'][g])]):
                                accumulator[m][str(t)].update(score)
            rows.append(batch)
            for method in ARMS:
                for step in map(str,TIMES):
                    grand[method][step].update(batch[method][step])
        groups[name],strata[name] = grand,parts
        paired[name] = {r:{str(t):compare(rows,r,str(t)) for t in TIMES} for r in ARMS[1:]}
    decision = {r:[t for t in TIMES if all(paired[g][r][str(t)]['win'] for g in GROUPS)] for r in ARMS[1:]}
    samples = Counter(x for pairlist in records.values() for pair in pairlist for x in pair['raw'])
    prior = {x for raw in old_rows.values() for x in raw}
    overlap = dict(other_old=len(prior.intersection(samples)),other_tasks=sum(v>1 for v in samples.values()))
    return dict(groups=GROUPS,fields=FIELDS,arms=ARMS,sizes=SIZES,steps=TIMES,layouts=layouts,
                scores=groups,paired=paired,strata=strata,decision=decision,overlap=overlap)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    assert 1<=args.jobs<=4
    if args.out.exists():
        raise FileExistsError(args.out)
    base = pinned(args.base)
    old = {k:q['stream'] for k,q in base['evidence'].items()}
    jobs = [(str(seed),base['summary']['layouts'][str(seed)],old[str(seed)])
            for group in GROUPS.values() for seed in group]
    layouts,records,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,(seed,layout,history,cpu) in enumerate(pool.map(run_layout,jobs),1):
            layouts[seed],records[seed],times[seed] = layout,history,cpu
            if i%8==0:
                print(i,'of',len(jobs),'layouts complete')
    summary = summarize(layouts,records,old)
    data = encode(summary)
    template = Path(__file__).with_suffix('.html.in').read_text()
    page = template.replace('@SUMMARY@',data)
    args.out.mkdir(parents=True)
    hashes = []
    for filename,content in [('summary.json',data),('evidence.json',encode(records)),
                             ('resources.json',encode(times)),('comparison.html',page)]:
        buf = (content+'\n').encode()
        (args.out/filename).write_bytes(buf)
        hashes.append(f'{sha256(buf).hexdigest()}  {filename}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('Decisions',summary['decision'])


if __name__=='__main__':
    main()
