"""C109 self-review. Rebuild truth tables, candidate matrices and prefix mistake counts separately."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np

PINNED = dict(summary='f4ec01aa3d2b904a944d9df9ab75f1154e4b6e78b1e0abc97c17a2c1f8a835da',
              evidence='fa4cd79cc537f28673455175f38da366a7264749780ac44fb658850bc5675066')
GROUPS = dict(earlier=list(range(10101,10125))+list(range(10501,10525)),later=list(range(10701,10749)))
STEPS = [8,16,32,64]
METHODS = ['Search','Shuffled','Told','Scratch','Quartet','Direct']
WIDTHS = dict(Search=224,Shuffled=224,Told=8,Scratch=3584,Quartet=384,Direct=0)
HEAD = ['chosen','reverse','ties','loss','live','errors','unseen','novel_errors','whole','route','possible',
        'rev_errors','rev_novel','rev_whole','active','missed','excess','outside']
ROUTES = list(combinations(range(8),2))
GATES = ('1000','0111','0100','1011','0010','1101','0001','1110')
LOOKUP = np.array([list(map(int,g)) for g in GATES],dtype=np.uint8).T
R = range(8)


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_old(row,model,stream):
    w = model['wires']
    assert len(stream)==2048 and all(t in GATES for t in row['hidden']+model['secret']['gates'])
    assert len(row['pairs'])==len(row['routes'])==len(row['hidden'])==8
    low = [u['table'] for u in model['stats']['Last']['senders']]
    high = [u['table'] for u in model['stats']['Last']['readers']]
    assert row['pairs']==w['pairs'] and row['routes']==w['routes'] and row['hidden']==model['secret']['lower']
    assert row['frozen']==low and row['upper']==high
    ring = [v[0] for v in row['pairs']]
    assert len(set(ring))==8
    assert [v[1] for v in row['pairs']]==ring[1:]+ring[:1]
    assert all(b==(a+2)%8 for a,b in row['routes'])
    domains = []
    for i in range(256):
        env = dict(zip(ring,f'{i:08b}',strict=True))
        domains.append(''.join(env.get(j,'0') for j in range(24)))
    def apply(x,tables,positions):
        return ''.join(f[int(x[a]+x[b],2)] for f,(a,b) in zip(tables,positions,strict=True))
    records = []
    for x in domains+stream[1024:1536]:
        got = apply(x,low,row['pairs'])
        actual = apply(x,row['hidden'],row['pairs'])
        records.append((got,apply(got,high,row['routes']),actual,apply(actual,model['secret']['gates'],row['routes'])))
    lower = [len({v[j]==y[j] for v,_,y,_ in records[:256]})==1 for j in R]
    upper = [all(v[j]==y[j] for _,v,_,y in records[:256]) for j in R]
    errors = [sum(v[j]!=y[j] for _,v,_,y in records[256:]) for j in R]
    content = bytes(int(bit) for k in (0,1) for r in records for bit in r[k])
    expected = dict(tables=digest([low,high]),forecasts=sha256(content).hexdigest(),
                    lower=sum(lower),upper=sum(upper),errors=sum(errors))
    assert row['before']==row['after']==expected
    assert lower==[bool(v['right']) for v in model['stats']['Last']['senders']]
    assert upper==[bool(v['functional']) for v in model['stats']['Last']['readers']]
    assert errors==[v['errors'] for v in model['stats']['Last']['readers']]
    return ring,lower


def rebuild_inputs(seed,pair,layout,ring,case,record,previous):
    raw = record['raw']
    stamp = '-'.join([seed,*map(str,pair)])
    wires = Random('display-'+stamp).sample(R,k=8)
    true = [k for k,v in enumerate(wires) if v in pair]
    original = [raw_index for j in pair for raw_index in layout['pairs'][j]]
    positions = Random('support-'+stamp).sample(original,k=4)
    assert case['wires']==wires and case['target']==true and case['quartet']==positions
    assert not any(set(original)==set(layout['pairs'][a]+layout['pairs'][b]) for a,b in layout['routes'])
    order = Random('order-'+stamp).sample(range(256),k=256)
    assert len(raw)==len(set(raw))==256 and case['order']==order
    assert not previous.intersection(raw)
    rng = Random('fill-'+stamp)
    for row,index in zip(raw,order,strict=True):
        assert len(row)==24 and set(row)<={'0','1'}
        while True:
            x = [str(rng.randrange(2)) for _ in range(24)]
            for q,c in zip(ring,f'{index:08b}',strict=True):
                x[q] = c
            guess = ''.join(x)
            if guess not in previous:
                assert row==guess
                previous.add(row)
                break
    rng_order = {k:Random(k+'-'+stamp).sample(range(WIDTHS[k]),k=WIDTHS[k]) for k in ('Search','Quartet','Scratch')}
    rng_order['Shuffled'] = rng_order['Search']
    index = ROUTES.index(tuple(true))
    rng_order['Told'] = [x-8*index for x in rng_order['Search'] if x//8==index]
    rng_order['Direct'] = []
    for method in METHODS:
        assert digest(rng_order[method])==record['logs'][method]['priority']
    x = np.array([list(map(int,row)) for row in raw],dtype=np.uint8).T
    pairs = np.array([x[a]*2+x[b] for a,b in layout['pairs']])
    q = np.array([int(''.join(row[j] for j in positions),2) for row in raw])
    assert np.bincount(q).tolist()==[16]*16
    def bits(tables):
        return np.array([[int(tables[j][u]) for u in pairs[j]] for j in R],dtype=np.uint8)
    target = bits(layout['hidden'])
    correct = bits(layout['frozen'])
    reassigned = bits([layout['frozen'][k] for k in layout['index']])
    labels = LOOKUP[2*target[pair[0]]+target[pair[1]]]
    assert case['rare']==[int(np.count_nonzero(y!=int(GATES[g][0] if g//2 else GATES[g][3]))//16)
                          for g,y in enumerate(labels.T)]
    return q,pairs,correct,reassigned,target,labels,rng_order,x


def matrices(method,case,pair_codes,true_messages,shuffled,x,layout):
    # Columns give complete functions. Raw alternatives explicitly construct both detectors.
    wire = case['wires']
    if method=='Direct':
        return None,None,None
    if method=='Quartet':
        quartet = case['quartet']
        partitions = []
        for a,b in combinations(quartet,2):
            if a==quartet[0]:
                c,d = [k for k in quartet if k not in (a,b)]
                partitions.append((a,b,c,d))
        left = np.stack([2*x[a]+x[b] for a,b,_,_ in partitions],axis=1)
        right = np.stack([2*x[c]+x[d] for _,_,c,d in partitions],axis=1)
        correct = [set(p[:2]) in [set(layout['pairs'][i]) for i in case['pair']] for p in partitions]
        channels = None
    else:
        routes = [tuple(case['target'])] if method=='Told' else ROUTES
        channels = [(wire[a],wire[b]) for a,b in routes]
        correct = [set(p)==set(case['pair']) for p in channels]
        values = shuffled if method=='Shuffled' else pair_codes if method=='Scratch' else true_messages
        left = np.stack([values[a] for a,_ in channels],axis=1)
        right = np.stack([values[b] for _,b in channels],axis=1)
    raw = method in ('Scratch','Quartet')
    if raw:
        a = (left[...,None]==np.arange(4)).astype(np.uint8)
        b = (right[...,None]==np.arange(4)).astype(np.uint8)
        keys = 2*a[:,:,:,None]+b[:,:,None,:]
    else:
        keys = left*2+right
    columns = LOOKUP[keys].reshape(256,-1)
    intended = np.repeat(correct,128 if raw else 8)
    assert columns.shape==(256,WIDTHS[method])
    return columns,intended,channels


def direct(q,target):
    table = {}
    cumulative = 0
    steps,guesses = [],[]
    for t,value in enumerate(q[:64],1):
        guesses.append(table.get(value,int(2*cumulative>t-1)))
        table[value] = int(target[t-1])
        cumulative += table[value]
        if t in STEPS:
            flags = [table.get(k,int(2*cumulative>t)) for k in range(16)]
            number = sum(x<<(15-i) for i,x in enumerate(flags))
            pred = np.array(flags)[q]
            steps.append(([number,number,1,0],pred,pred,-1))
    return np.array(guesses),steps,1


def fit(matrix,intended,sequence,truth,order):
    # All prefix losses from cumulative disagreement with the independently computed targets.
    scores = np.cumsum(sequence!=truth[:64,None],axis=0,dtype=np.uint8)
    chosen = np.argmin(scores,axis=1)
    answers = sequence[np.arange(64),np.r_[0,chosen[:-1]]]
    steps = []
    for t in STEPS:
        errors = scores[t-1]
        best = int(errors.min())
        ties = np.flatnonzero(errors==best)
        first,last = int(order[ties[0]]),int(order[ties[-1]])
        steps.append(([first,last,len(ties),best],matrix[:,first],matrix[:,last],int(intended[first])))
    available = int(np.any(np.all(matrix==truth[:,None],axis=0)))
    return answers,steps,available


def intervention(chosen,case,channels,actual,hidden,g,answer):
    expected,obtained = [np.zeros((8,256),dtype=bool) for _ in range(2)]
    for source,route,gate,out in ((hidden,case['pair'],g,expected),(actual,channels[chosen//8],chosen%8,obtained)):
        a,b = route
        key = source[a]*2+source[b]
        normal = LOOKUP[key,gate]
        if out is obtained:
            assert np.all(normal==answer)
        out[a] = LOOKUP[key^2,gate]!=normal
        out[b] = LOOKUP[key^1,gate]!=normal
    elsewhere = [j for j in R if j not in case['pair']]
    return [int(expected.sum()),int((expected&~obtained).sum()),int((obtained&~expected).sum()),
            int(obtained[elsewhere].sum())]


def verify_case(seed,layout,case,record,ring,correct,previous):
    pair = case['pair']
    q,keys,low,shuffled,hidden,labels,orders,x = rebuild_inputs(seed,pair,layout,ring,case,record,previous)
    assert case['correct']==sum(correct[j] for j in pair)
    assert set(case['results'])==set(record['logs'])==set(METHODS)
    for method in METHODS:
        matrix,intended,channels = matrices(method,case,keys,low,shuffled,x,layout)
        evidence = record['logs'][method]
        if method!='Direct':
            priority = np.array(orders[method])
            sequence = matrix[:64,priority]
        for g,truth in enumerate(labels.T):
            if method=='Direct':
                guesses,steps,available = direct(q,truth)
            else:
                guesses,steps,available = fit(matrix,intended,sequence,truth,priority)
            responses = guesses==truth[:64]
            assert evidence['guesses'][g]==''.join(map(str,guesses))
            assert evidence['reports'][g]==''.join('1' if v else '0' for v in responses)
            for ix,(t,result) in enumerate(zip(STEPS,steps,strict=True)):
                info,pred,other,projected = result
                missing = np.bincount(q[:t],minlength=16)[q]==0
                errors = pred!=truth
                reverse = other!=truth
                assert info[3]==errors[:t].sum()==reverse[:t].sum()
                cost = [0]*4
                if t>=32 and method in ('Told','Search','Shuffled'):
                    cost = intervention(info[0],case,channels,shuffled if method=='Shuffled' else low,hidden,g,pred)
                expected = list(map(int,[*info,(~responses[:t]).sum(),errors[t:].sum(),missing.sum(),errors[missing].sum(),
                                         errors.sum(),projected,available,reverse[t:].sum(),reverse[missing].sum(),
                                         reverse.sum(),*cost]))
                assert case['results'][method][ix][g]==expected,(seed,pair,method,t,g,expected,case['results'][method][ix][g])


def verify_layout(job):
    seed,row,records,legacy,old = job
    ring,correct = verify_old(row,legacy,old)
    random = Random('derange-'+seed)
    order = list(R)
    while any(i==j for i,j in enumerate(order)):
        order = random.sample(R,k=8)
    assert order==row['index']
    cases = [pair for pair in ROUTES if set(pair) not in list(map(set,row['routes']))
             and set(row['pairs'][pair[0]]).isdisjoint(row['pairs'][pair[1]])]
    assert len(cases)==12 and cases==[tuple(z['pair']) for z in row['cases']]
    previous = set(old)
    for case,data in zip(row['cases'],records,strict=True):
        verify_case(seed,row,case,data,ring,correct,previous)
    return seed


def panel(values,t):
    if not len(values):
        return {}
    q = dict(zip(HEAD,values.T,strict=True))
    sums = {k:int(q[k].sum()) for k in ('live','errors','unseen','whole','possible','active','missed','excess','outside')}
    sums.update(tasks=len(values),tests=len(values)*(256-t),novel=int(q['novel_errors'].sum()),
                exact=int((q['whole']==0).sum()),intended=int((q['route']==1).sum()),
                alternative=int(((q['whole']==0)&(q['route']==0)).sum()),conflicts=int(q['loss'].sum()),
                inconsistent=int((q['loss']>0).sum()),ties=int((q['ties']>1).sum()),solutions=int(q['ties'].sum()),
                reverse=int(q['rev_errors'].sum()),reverse_novel=int(q['rev_novel'].sum()),
                reverse_exact=int((q['rev_whole']==0).sum()))
    return sums


def combined(summary,records,legacy):
    assert summary['groups']==GROUPS and summary['steps']==STEPS and summary['sizes']==WIDTHS
    assert summary['fields']==HEAD and summary['arms']==METHODS
    assert set(summary['layouts'])==set(records)==set(map(str,GROUPS['earlier']+GROUPS['later']))
    prior,sequences,duplicates = set(),set(),set()
    for group,keys in GROUPS.items():
        cases = []
        for seed in map(str,keys):
            prior.update(legacy[seed]['stream'])
            for case in records[seed]:
                duplicates |= sequences.intersection(case['raw'])
                sequences.update(case['raw'])
            cases.extend(summary['layouts'][seed]['cases'])
        rare = np.array([c['rare'] for c in cases]).ravel()
        undamaged = np.repeat([c['correct']==2 for c in cases],8)
        filters = dict(rare1=rare==1,rare3=rare==3,rare9=rare==9,intact=undamaged,damaged=~undamaged)
        comparisons = {}
        for method in METHODS:
            matrix = np.array([c['results'][method] for c in cases])
            assert matrix.shape==(len(keys)*12,4,8,len(HEAD))
            comparisons[method] = {}
            for i,t in enumerate(STEPS):
                raw = matrix[:,i].reshape(-1,len(HEAD))
                assert panel(raw,t)==summary['scores'][group][method][str(t)]
                for part,which in filters.items():
                    assert panel(raw[which],t)==summary['strata'][group][part][method][str(t)]
                per_layout = raw.reshape(len(keys),96,len(HEAD))
                exact = (per_layout[:,:,HEAD.index('whole')]==0).sum(axis=1)
                errors = per_layout[:,:,HEAD.index('errors')].sum(axis=1)
                comparisons[method][t] = np.stack([exact,-errors])
        for m in METHODS[1:]:
            for t in STEPS:
                changes = comparisons['Search'][t]-comparisons[m][t]
                counts = []
                for values in changes:
                    total = int(values.sum())
                    counts.append(dict(gain=total,wins=int((values>0).sum()),losses=int((values<0).sum()),
                                       omit=bool(np.all(total-values>0))))
                correct = dict(exact=counts[0],errors=counts[1],win=bool(np.all(changes.sum(axis=1)>0)),
                               stable=all(row['omit'] for row in counts))
                assert summary['paired'][group][m][str(t)]==correct
    assert summary['overlap']==dict(other_old=len(prior&sequences),other_tasks=len(duplicates))
    choices = {m:[t for t in STEPS if all(summary['paired'][g][m][str(t)]['win'] for g in GROUPS)]
               for m in METHODS[1:]}
    assert summary['decision']==choices


def verify(base,out,jobs):
    assert 1<=jobs<=4
    past = {}
    for key,digest in PINNED.items():
        buf = (base/(key+'.json')).read_bytes()
        assert sha256(buf).hexdigest()==digest
        past[key] = json.loads(buf)
    names = ['summary.json','evidence.json','resources.json','comparison.html']
    data = [(out/k).read_bytes() for k in names]
    assert (out/'SHA256SUMS').read_text()==''.join(sha256(buf).hexdigest()+'  '+name+'\n'
                                               for buf,name in zip(data,names,strict=True))
    summary,records,times = map(json.loads,data[:3])
    template = Path(__file__).with_name('recombine_detectors.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert data[-1].decode()==template.replace('@SUMMARY@',data[0].decode().rstrip('\n'))+'\n'
    assert set(records)==set(times)
    combined(summary,records,past['evidence'])
    work = []
    for seed,row in summary['layouts'].items():
        assert len(times[seed])==12
        for batch in times[seed]:
            assert set(batch)==set(METHODS)
            for result in batch.values():
                assert set(result)=={'training','prepare','scoring'}
                assert min(result.values())>=0 and min(result['training'],result['scoring'])>0
        work.append((seed,row,records[seed],past['summary']['layouts'][seed],past['evidence'][seed]['stream']))
    with ProcessPoolExecutor(jobs) as executor:
        for i,seed in enumerate(executor.map(verify_layout,work),1):
            if i%8==0:
                print('Verified',i,'layouts and',i*96*len(METHODS),'transfers')
    print('All old predictions, streams, prefix choices, ties, feedback, interventions, totals, decisions and viewer verified')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    verify(args.base,args.out,args.jobs)
