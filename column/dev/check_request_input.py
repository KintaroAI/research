"""C111 self-review. Restore detector learning independently and reconstruct all conditional routes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np

import check_context_bits as detector
import check_recombine_detectors as wire


PIN = dict(summary='331e3f0401b41e71150ec563ea4e86a24aedfcc4009af5fd0be04a4fa84b915d',
           evidence='798178b5924acf9640f30be13e6ae1c6178f036e27130e5fdf369ccb42d78bc0')
GROUPS = dict(earlier=list(range(10101,10125))+list(range(10501,10525)),later=list(range(10701,10749)),
              fresh=list(range(11101,11197)))
METHODS = ['Request','Stay','Blind','Fresh','Majority','Always','Request32','Stay32','Majority32']
STRATA = ['all','possible','impossible','initial','late','silent']
HEADER = ['chosen','loss','ties','errors','novel','whole','live','intended']


def restore(seed,network,history):
    old = history['stream']
    wires,hidden,ring,_ = detector.prior.world(seed,old)
    facts = detector.prior.answers(wires,hidden,old)
    reference = detector.prior.oracle(wires,hidden,old,facts)
    stats,log,_ = detector.restore_arm(old,wires,hidden,reference,facts,'Last')
    assert wire.digest(stats)==history['stats'] and wire.digest(log)==history['training']
    model = dict(wires=wires,secret=hidden,stats=dict(Last=stats))
    assert ring==wire.verify_old(network,model,old)[0]
    pairs = [list(v) for v in combinations(range(8),2) if set(v) not in list(map(set,wires['routes'])) and
             len(set(wires['pairs'][v[0]]+wires['pairs'][v[1]]))==4]
    assert pairs==[c['pair'] for c in network['cases']] and len(pairs)==12
    return ring


def prefix(matrix,target,order):
    values = matrix[:32,order]
    scores = np.cumsum(values!=target[:32,None],axis=0,dtype=np.uint8)
    selected = np.r_[0,scores[:-1].argmin(axis=1)]
    predictions = values[np.arange(32),selected]
    guesses = ''.join(map(str,predictions))
    reports = ''.join(str(int(a==b)) for a,b in zip(predictions,target[:32],strict=True))
    return guesses,reports,scores[-1]


def branch(matrix,target,order,ranks,previous,offset,empty=False):
    """Recompute training errors from sets of paid indices, without incremental state."""
    unseen = set(range(32))
    rows = [] if empty else list(range(32))
    for a in previous:
        assert a[0] in unseen
        unseen.remove(a[0])
        if not empty:
            rows.append(32+a[0])
    states,questions,values = [],[],[]
    for j in range(offset,5):
        loss = np.count_nonzero(matrix[rows]!=target[rows,None],axis=0)
        indices = np.flatnonzero(loss==loss.min())
        selected = order[loss[order]==loss.min()]
        h = int(selected[0])
        states.append([h,int(selected[-1]),int(loss.min()),len(indices)])
        if j==4:
            break
        counts = matrix[32:64,indices].sum(axis=1).tolist()
        values.append(counts)
        def smaller(row):
            return min(counts[row],len(indices)-counts[row])
        best = max((x for x in ranks[j] if x in unseen),key=smaller)
        guess = int(matrix[32+best,h])
        questions.append([best,smaller(best),counts[best],guess,int(guess==target[32+best])])
        unseen.remove(best)
        rows.append(32+best)
    return states,questions,values


def score(state,truth,domain,novel,live):
    matrix,route,_ = domain
    h,_,loss,ties = state
    wrong = matrix[:,h]!=truth
    return [h,loss,ties,int(sum(wrong[64:].tolist())),int(wrong[novel].sum()),int(wrong.sum()),live,int(route[h])]


def default(rows,truth,strict,live,previous):
    if previous[1]==0:
        return previous
    bit = int(sum(int(truth[j]) for j in rows)>len(rows)/2)
    wrong = truth!=bit
    return [-1-bit,int(wrong[rows].sum()),1,int(wrong[64:].sum()),int(wrong[strict].sum()),int(wrong.sum()),live,0]


def mistakes(path):
    return len(path)-sum(x[-1] for x in path)


def check_case(seed,layout,ring,c,log,seen,reference):
    key = '-'.join([seed,*map(str,c['pair'])])
    ranks = [Random('offer-'+key+'-'+str(i)).sample(range(32),k=32) for i in range(4)]
    assert log['rankings']==ranks
    q,bits,signals,shuffled,hidden,labels,priors,x = wire.rebuild_inputs(seed,c['pair'],layout,ring,c,log,seen)
    strict = np.bincount(q[:64],minlength=16)[q]==0
    assert c['novel']==strict.sum() and len(c['trials'])==8
    if reference:
        known,hist = reference
        assert all(known[k]==c[k] for k in ('pair','wires','target','novel'))
        assert hist['rankings']==ranks and hist['Search']==log['prefix']['Search'] and hist['Scratch']==log['prefix']['Scratch']
    results = [{} for _ in range(8)]
    for method in ('Search','Scratch'):
        domain = wire.matrices(method,c,bits,signals,shuffled,x,layout)
        orders = np.array(priors[method])
        matrix = domain[0]
        hashes = []
        for g,row in enumerate(c['trials']):
            truth = labels[:,g]
            guesses,reports,loss = prefix(matrix,truth,orders)
            history = log['prefix'][method]
            assert (guesses,reports)==(history['guesses'][g],history['reports'][g])
            hashes.append(loss)
            stages,actions,counts = branch(matrix,truth,orders,ranks,[],0)
            live = reports.count('0')
            assert row[method]==dict(states=stages,actions=actions,live=live,votes=wire.digest(counts))
            scores = [score(v,truth,domain,strict,live+mistakes(actions[:t])) for t,v in enumerate(stages)]
            if reference:
                prior = known[method][g]
                assert prior['Split']['actions']==actions and prior['Split']['scores']==counts
                for state,result,old in zip(stages,scores,[prior['base']]+prior['Split']['states'],strict=True):
                    assert old[:4]==state and old[4:7]==result[3:6] and old[9]==result[7]
            if method=='Search':
                representable = bool((matrix==truth[:,None]).all(axis=0).any())
                assert row['possible']==int(representable)
                when = next((i for i,v in enumerate(stages) if v[2]),5)
                assert when==row['switch'] and (not representable or when==5)
                paid = list(range(32))+[32+a[0] for a in actions]
                results[g].update(Stay32=scores[0],Stay=scores[-1],
                    Majority32=default(paid[:32],truth,strict,live,scores[0]),
                    Majority=default(paid,truth,strict,scores[-1][6],scores[-1]))
                continue
            results[g]['Always'] = scores[-1]
            expected = set(layout['schedule'])-{'5'}
            assert set(row['bought'])==expected
            when = row['switch']
            for replay,keys in [(True,sorted(expected)),(False,[str(when)] if when<5 else [])]:
                for txt in keys:
                    t = int(txt)
                    previous = row['Search']['actions'][:t]
                    route = row['bought'][txt] if replay else row['fresh']
                    learned,extra,_ = branch(matrix,truth,orders,ranks,previous,t,empty=not replay)
                    paid = previous+extra
                    assert len(set(v[0] for v in paid))==4
                    assert route['states']==learned and route['actions']==extra
                    result = score(learned[-1],truth,domain,strict,row['Search']['live']+mistakes(paid))
                    assert result==route['result']
                    if replay:
                        assert not any(v[2] for v in learned)
                        if not t:
                            assert route['before']==score(learned[0],truth,domain,strict,row['Search']['live'])
                            assert extra==actions and learned==stages
            r = results[g]
            r['Request32'] = row['bought']['0']['before'] if when==0 else r['Stay32']
            if when==5:
                r['Request'] = r['Fresh'] = r['Stay']
                assert 'fresh' not in row
            else:
                r['Request'] = row['bought'][str(when)]['result']
                r['Fresh'] = row['fresh']['result']
            assert r==row['results']
        assert sha256(np.stack(hashes).tobytes()).hexdigest()==log['prefix'][method]['loss']


def check_layout(job):
    seed,layout,history,reference = job
    ring = restore(seed,layout,history)
    used = set(history['stream'])
    if reference:
        assert reference[0]['before']==layout['before']==reference[0]['after']
    pattern = Counter(str(r['switch']) for c in layout['cases'] for r in c['trials'])
    assert dict(pattern)==layout['schedule'] and sum(pattern.values())==96
    for i,(case,log) in enumerate(zip(layout['cases'],history['cases'],strict=True)):
        known = (reference[0]['cases'][i],reference[1]['cases'][i]) if reference else None
        check_case(seed,layout,ring,case,log,used,known)
    return seed


def cost(name,at):
    steps = 0 if name.endswith('32') else 4
    switch = name in ('Request','Request32','Fresh','Blind') and at<=steps
    raw_start = name=='Always'
    rows = 32+steps
    n = 0 if raw_start else 32+(at if switch else steps)
    questions_before = max(0,n-32)
    past = n if switch and name!='Fresh' else 0
    raw = (32 if raw_start else 0)+past
    if n<rows:
        raw += 32-questions_before
    messages = (32 if n else 0)+(32 if questions_before else 0)
    saved = n*17 if name in ('Request','Blind','Request32') else 0
    pred = messages*224+raw*3584
    updates = n*224+(rows-n+past)*3584
    screen = sum((224 if i<n else 3584)*32 for i in range(32,rows))
    return dict(labels=rows,requests=int(switch),stored=saved,signal_bits=messages*8,raw_bits=raw*16,replay=past,
                predict=pred,updates=updates,screen=screen,work=pred+updates+screen,raw_deploy=int(raw_start or switch))


def single(name,r,novel,t):
    chosen = r['results']
    result = (chosen['Stay'] if t==5 else r['bought'][str(t)]['result']) if name=='Blind' else chosen[name]
    base = chosen['Stay32' if name.endswith('32') else 'Stay']
    h,loss,ties,held,strict,total,live,intended = result
    answer = dict(tasks=1,held=192,unseen=novel,exact=int(not total),errors=held,novel=strict,live=live,
                  intended=intended,gain=int(not total and base[5]>0),lost=int(total>0 and not base[5]),tied=int(ties>1))
    answer.update(cost(name,t))
    return answer


def aggregate(summary):
    assert summary['fields']==HEADER and summary['groups']==GROUPS and summary['arms']==METHODS
    assert summary['parts']==STRATA and summary['weight']==96
    assert set(summary['layouts'])==set(map(str,sum(GROUPS.values(),[])))
    for group,seeds in GROUPS.items():
        sums = {n:{k:Counter() for k in METHODS} for n in STRATA}
        blocks = []
        for seed in map(str,seeds):
            cases = summary['layouts'][seed]['cases']
            trials = [(r,c['novel']) for c in cases for r in c['trials']]
            schedule = Counter(r['switch'] for r,_ in trials)
            assert sum(schedule.values())==96
            block = {m:Counter() for m in METHODS}
            for row,n in trials:
                t = row['switch']
                groups = ['all','possible'] if row['possible'] else ['all','impossible','initial' if not t else 'silent' if t==5 else 'late']
                for name in METHODS:
                    times = schedule if name=='Blind' else {t:96}
                    for moment,factor in times.items():
                        vals = {k:factor*v for k,v in single(name,row,n,moment).items()}
                        for b in groups:
                            sums[b][name].update(vals)
                        block[name].update(vals)
            for k in ('labels','stored','screen','updates','requests','replay','predict','work','signal_bits','raw_bits'):
                assert block['Blind'][k]==block['Request'][k]
            blocks.append(block)
        assert sums==summary['scores'][group]
        for rival in METHODS[1:6]:
            comparison = {}
            for goal,sign in [('exact',1),('errors',-1)]:
                diff = [sign*(b['Request'][goal]-b[rival][goal]) for b in blocks]
                comparison[goal] = dict(gain=sum(diff),wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),
                                        omit=all(sum(diff)>x for x in diff))
            comparison['win'] = all(v['gain']>0 for v in comparison.values())
            comparison['stable'] = comparison['exact']['omit'] and comparison['errors']['omit']
            assert comparison==summary['paired'][group][rival]
    p = summary['paired']['fresh']
    z = summary['scores']['fresh']['all']
    assert summary['decision']==dict(trigger=p['Stay']['win'] and p['Blind']['win'],replay=p['Fresh']['win'],
                                      fallback=p['Majority']['win'],always=p['Always']['win'] and z['Request']['work']<z['Always']['work'])


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    assert 1<=args.jobs<=4
    known = {}
    for name,pin in PIN.items():
        buf = (args.base/(name+'.json')).read_bytes()
        assert sha256(buf).hexdigest()==pin
        known[name] = json.loads(buf)
    names = ['summary.json','evidence.json','resources.json','comparison.html']
    content = [(args.out/q).read_bytes() for q in names]
    assert (args.out/'SHA256SUMS').read_text()==''.join(sha256(buf).hexdigest()+'  '+name+'\n'
                                                    for name,buf in zip(names,content,strict=True))
    template = Path(__file__).with_name('request_input.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert template.replace('@SUMMARY@',content[0].decode().rstrip('\n'))+'\n'==content[3].decode()
    summary,history,times = map(json.loads,content[:3])
    aggregate(summary)
    assert set(summary['layouts'])==set(history)==set(times)
    jobs = []
    for key,row in summary['layouts'].items():
        assert set(times[key])=={'old','standard','requests'} and min(times[key].values())>0
        ref = None if int(key) in GROUPS['fresh'] else (known['summary']['layouts'][key],known['evidence'][key])
        jobs.append((key,row,history[key],ref))
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,_ in enumerate(pool.map(check_layout,jobs),1):
            if i%16==0:
                print('Verified',i,'layouts and',i*96,'tasks')
    print('Verified C107 training, C110 replication, histories, purchases, predictions, costs, verdict and viewer')


if __name__=='__main__':
    main()
