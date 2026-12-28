"""C111. A positive minimum loss can trigger an explicitly charged history request."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

import context_bits as c107
import recombine_detectors as c109
import request_examples as c110

PINS = dict(summary='331e3f0401b41e71150ec563ea4e86a24aedfcc4009af5fd0be04a4fa84b915d',
            evidence='798178b5924acf9640f30be13e6ae1c6178f036e27130e5fdf369ccb42d78bc0')
GROUPS = dict(**c110.GROUPS,fresh=list(range(11101,11197)))
ARMS = ('Request','Stay','Blind','Fresh','Majority','Always','Request32','Stay32','Majority32')
PARTS = ('all','possible','impossible','initial','late','silent')
FIELDS = ('chosen','loss','ties','errors','novel','whole','live','intended')
NEVER = 5
WEIGHT = 96


def pinned(root):
    loaded = {}
    for name,expected in PINS.items():
        raw = (root/(name+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==expected
        loaded[name] = json.loads(raw)
    return loaded


def detectors(seed):
    stream,wires,secret = c107.prior.problem(int(seed),None)
    ref,facts = c107.prior.reference(stream,wires,secret)
    fit = c107.train(c107.prior.practice(stream[:1024],wires,secret),wires,'Last')
    stats,_ = c107.evaluate(fit,stream,wires,secret,ref,facts,'Last')
    model = dict(wires=wires,secret=secret,ref=ref,stats=dict(Last=stats))
    raw = list(map(c107.bits,stream))
    row = dict(pairs=wires['pairs'],routes=wires['routes'],hidden=secret['lower'],
               frozen=[q['table'] for q in stats['senders']],upper=[q['table'] for q in stats['readers']],
               index=c109.unrelated(seed))
    row['before'] = c109.retention(model,row['frozen'],row['upper'],raw)
    return row,model,dict(stream=raw,training=c109.digest(fit[2]),stats=c109.digest(stats))


def trigger(states):
    """Return the first paid boundary at which no perfect explanation survives."""
    for t,state in enumerate(states):
        if state[2]>0:
            return t
    return NEVER


def paid_rows(prefix,questions):
    ids = list(range(32))
    recovered = list(map(int,prefix))
    for row,_,_,guess,report in questions:
        assert 0<=row<32 and row+32 not in ids
        ids.append(row+32)
        recovered.append(int(guess==report))
    assert len(ids)==len(recovered)<=36
    return ids,np.array(recovered,dtype=np.uint8)


def recover(log,g):
    return ''.join(str(int(a==b)) for a,b in zip(log['guesses'][g],log['reports'][g],strict=True))


def raw_access(inputs,paid,replay):
    """Release only requested rows. Closed offers never enter the replacement model."""
    t = len(paid)-32
    historic = inputs[paid] if replay else None
    remaining = [(j,inputs[j+32]) for j in range(32) if j+32 not in paid] if t<4 else []
    return historic,remaining


def restart(order,history,answers,offers,rankings,reply):
    """Fit Scratch from a paid history or from an empty state and ask only remaining questions."""
    loss = np.zeros(len(order),dtype=np.uint8)
    if history is not None:
        assert len(history)==len(answers)==36-len(rankings)
        for x,y in zip(history,answers,strict=True):
            loss += c109.predictions('Scratch',x)[order]!=y
    else:
        assert answers is None
    states = [c110.snapshot(loss,order)]
    actions = []
    if rankings:
        available = np.zeros(32,dtype=bool)
        proposals = np.zeros((32,len(order)),dtype=np.uint8)
        for j,x in offers:
            assert not available[j]
            available[j] = True
            proposals[j] = c109.predictions('Scratch',x)[order]
        assert available.sum()==28+len(rankings)
        for rank in rankings:
            _,row,peak,ones = c110.screen(proposals,loss,available,rank)
            prediction = int(proposals[row,loss.argmin()])
            report = reply(row,prediction)
            available[row] = False
            loss += proposals[row]!=(prediction==report)
            actions.append([row,peak,int(ones[row]),prediction,report])
            states.append(c110.snapshot(loss,order))
    return dict(states=states,actions=actions)


def scored(name,state,matrix,actual,strict,live,target):
    h,_,loss,ties = state
    if h<0:
        wrong = actual!=(-h-1)
        route = 0
    else:
        wrong = actual!=matrix[:,h]
        route = int(list(c109.PAIRS[h//(8 if name=='Search' else 128)])==target)
    return [h,loss,ties,int(wrong[64:].sum()),int(wrong[strict].sum()),int(wrong.sum()),live,route]


def default(answers,backup):
    if backup[2]==0:
        return backup
    ones = int(answers.sum())
    bit = int(ones*2>len(answers))
    return [-1-bit,-1-bit,min(ones,len(answers)-ones),1]


def errors(questions):
    return sum(r[4]==0 for r in questions)


def base_case(seed,pair,model,layout,used,reference):
    case,raw,priors = c109.task(seed,pair,model['wires'],used)
    stamp = '-'.join([seed,*map(str,pair)])
    ranks = [np.array(Random(f'offer-{stamp}-{i}').sample(range(32),32)) for i in range(4)]
    x = np.array([list(map(int,z)) for z in raw],dtype=np.uint8)
    quartet = c109.raw_code(x,case['quartet'])
    strict = ~np.isin(quartet,quartet[:64])
    keys = c109.input_keys(x,layout['pairs'])
    messages = c109.apply(keys,layout['frozen'])
    hidden = c109.apply(keys,layout['hidden'])
    labels = c109.GATES[2*hidden[:,pair[0]]+hidden[:,pair[1]]]
    case.update(rare=[int((v!=g%2).sum()//16) for g,v in enumerate(labels.T)],
                novel=int(strict.sum()),trials=[dict(results={},bought={}) for _ in range(8)])
    evidence = dict(raw=raw,logs={n:dict(priority=c109.digest(p)) for n,p in priors.items()},
                    rankings=[v.tolist() for v in ranks],prefix={})
    if reference:
        previous,original = reference
        for field in ('pair','wires','target','novel'):
            assert case[field]==previous[field]
        assert evidence['rankings']==original['rankings']
    full = {}
    for name,source in [('Search',messages),('Scratch',keys)]:
        available = source[:,case['wires']]
        priority = np.array(priors[name])
        visible = np.stack([c109.predictions(name,z)[priority] for z in available[:64]])
        prefix,log = c110.initial(c110.practice(visible[:32],labels[:32]),len(priority))
        evidence['prefix'][name] = log
        if reference:
            assert original[name]==log
        full[name] = np.stack([c109.predictions(name,z) for z in available])
        for g,trial in enumerate(case['trials']):
            branch = c110.ask('Split',prefix[g],visible[32:],c110.oracle(labels[32:64,g]),priority,ranks)
            path = dict(states=[c110.snapshot(prefix[g],priority)]+branch['states'],actions=branch['actions'],
                        live=log['reports'][g].count('0'),votes=c109.digest(branch['scores']))
            trial[name] = path
            forecasts = [scored(name,h,full[name],labels[:,g],strict,path['live']+errors(path['actions'][:t]),case['target'])
                         for t,h in enumerate(path['states'])]
            if reference:
                earlier = previous[name][g]
                assert earlier['Split']['actions']==path['actions'] and earlier['Split']['scores']==branch['scores']
                for state,score,old in zip(path['states'],forecasts,[earlier['base']]+earlier['Split']['states'],strict=True):
                    assert state==old[:4] and score[3:6]==old[4:7] and score[7]==old[9]
            if name=='Search':
                trial['possible'] = int(np.any(np.all(full[name]==labels[:,g,None],axis=0)))
                if reference:
                    assert trial['possible']==previous[name][g]['possible']
                trial['switch'] = trigger(path['states'])
                assert trial['switch']==NEVER or not trial['possible']
                trial['results'].update(Stay32=forecasts[0],Stay=forecasts[4])
                for t in (0,4):
                    _,y = paid_rows(recover(log,g),path['actions'][:t])
                    trial['results']['Majority'+('32' if t==0 else '')] = scored(
                        name,default(y,path['states'][t]),None if path['states'][t][2] else full[name],
                        labels[:,g],strict,forecasts[t][6],case['target'])
            else:
                trial['results']['Always'] = forecasts[4]
    context = dict(raw=keys[:64,case['wires']],matrix=full['Scratch'],labels=labels,strict=strict,
                   order=np.array(priors['Scratch']),ranks=ranks)
    return case,evidence,context


def counterfactual(case,evidence,data,t,g,replay):
    """Calculate the potential outcome for a given switching time, never using later Search reports."""
    path = case['trials'][g]['Search']
    prior = path['actions'][:t]
    ids,y = paid_rows(recover(evidence['prefix']['Search'],g),prior)
    history,offers = raw_access(data['raw'],ids,replay)
    truth = data['labels'][:,g]
    route = restart(data['order'],history,y if replay else None,offers,data['ranks'][t:],c110.oracle(truth[32:64]))
    assert not {j-32 for j in ids[32:]}.intersection(a[0] for a in route['actions'])
    live = path['live']+errors(prior)+errors(route['actions'])
    route['result'] = scored('Scratch',route['states'][-1],data['matrix'],truth,data['strict'],live,case['target'])
    if replay:
        assert all(state[2]==0 for state in route['states'])
        if t==0:
            base = case['trials'][g]['Scratch']
            assert route['states']==base['states'] and route['actions']==base['actions']
            route['before'] = scored('Scratch',route['states'][0],data['matrix'],truth,data['strict'],
                                     path['live'],case['target'])
    return route


def resolve(case,evidence,data,schedule):
    for g,trial in enumerate(case['trials']):
        branches = trial['bought']
        for t in schedule:
            if t!=NEVER:
                branches[str(t)] = counterfactual(case,evidence,data,t,g,True)
        when = trial['switch']
        scores = trial['results']
        scores['Request32'] = branches['0']['before'] if when==0 else scores['Stay32']
        if when<NEVER:
            trial['fresh'] = counterfactual(case,evidence,data,when,g,False)
            scores['Request'] = branches[str(when)]['result']
            scores['Fresh'] = trial['fresh']['result']
        else:
            scores['Request'] = scores['Fresh'] = scores['Stay']


def run(job):
    seed,reference = job
    start = process_time()
    layout,model,history = detectors(seed)
    if reference:
        assert reference[0]['before']==layout['before']
    prior = process_time()
    used = set(history['stream'])
    layout['cases'],history['cases'],data = [],[],[]
    for j,pair in enumerate(c109.eligible(model['wires'])):
        known = (reference[0]['cases'][j],reference[1]['cases'][j]) if reference else None
        case,evidence,context = base_case(seed,pair,model,layout,used,known)
        layout['cases'].append(case)
        history['cases'].append(evidence)
        data.append(context)
    schedule = Counter(t['switch'] for c in layout['cases'] for t in c['trials'])
    assert sum(schedule.values())==WEIGHT
    layout['schedule'] = {str(k):v for k,v in schedule.items()}
    changed = process_time()
    for c,e,d in zip(layout['cases'],history['cases'],data,strict=True):
        resolve(c,e,d,schedule)
    layout['after'] = c109.retention(model,layout['frozen'],layout['upper'],history['stream'])
    assert layout['before']==layout['after']
    return seed,layout,history,dict(old=prior-start,standard=changed-prior,requests=process_time()-changed)


def buckets(row):
    if row['possible']:
        return ('all','possible')
    t = row['switch']
    return ('all','impossible','initial' if t==0 else 'silent' if t==NEVER else 'late')


def cost(arm,t):
    """Logical per-task operations. Prediction, counter update and screen entry each count once."""
    count = 0 if arm.endswith('32') else 4
    pure = arm=='Always'
    switch = t<=count and arm in ('Request32','Request','Blind','Fresh')
    cache = arm in ('Request32','Request','Blind')
    stay = 0 if pure else t if switch else count
    active = count-stay
    replay = 32+t if switch and cache else 0
    writes = (32+stay)*17 if cache else 0
    signal = (0 if pure else 32)+(32 if stay else 0)
    pairs = (32 if pure else 0)+replay+((32-stay) if active else 0)
    predict = signal*224 + pairs*3584
    updates = ((0 if pure else 32)+stay)*224 + ((32 if pure else 0)+replay+active)*3584
    screens = 32*(224*stay+3584*active)
    return dict(labels=32+count,requests=int(switch),stored=writes,signal_bits=8*signal,raw_bits=16*pairs,
                replay=replay,predict=predict,updates=updates,screen=screens,work=predict+updates+screens,
                raw_deploy=int(pure or switch))


def aggregate(layouts):
    totals,pairs = {},{}
    for group,seeds in GROUPS.items():
        grand = {b:{m:Counter() for m in ARMS} for b in PARTS}
        batches = []
        for seed in map(str,seeds):
            src = layouts[seed]
            batch = {a:Counter(dict(exact=0,errors=0)) for a in ARMS}
            for case in src['cases']:
                for row in case['trials']:
                    baseline = row['results']['Stay']
                    for name in ARMS:
                        if name=='Blind':
                            variants = [(int(t),n,row['bought'][t]['result'] if int(t)!=NEVER else baseline)
                                        for t,n in src['schedule'].items()]
                        else:
                            variants = [(row['switch'],WEIGHT,row['results'][name])]
                        for time,weight,score in variants:
                            h,loss,ties,wrong,novel,whole,live,route = score
                            old = row['results']['Stay32' if name.endswith('32') else 'Stay']
                            one = dict(tasks=1,held=192,unseen=case['novel'],exact=int(whole==0),errors=wrong,
                                       novel=novel,live=live,intended=route,gain=int(not whole and old[5]>0),
                                       lost=int(whole>0 and not old[5]),tied=int(ties>1),**cost(name,time))
                            weighted = {k:v*weight for k,v in one.items()}
                            for b in buckets(row):
                                grand[b][name].update(weighted)
                            batch[name].update(weighted)
            for field in ('requests','replay','stored','work','signal_bits','raw_bits','labels'):
                assert batch['Request'][field]==batch['Blind'][field]
            batches.append(batch)
        totals[group] = grand
        pairs[group] = {m:c109.compare([{'Search':{'end':r['Request']},m:{'end':r[m]}}
                                         for r in batches],m,'end') for m in ARMS[1:6]}
    fresh = pairs['fresh']
    trigger = fresh['Stay']['win'] and fresh['Blind']['win']
    work = totals['fresh']['all']
    decisions = dict(trigger=trigger,replay=fresh['Fresh']['win'],fallback=fresh['Majority']['win'],
                     always=fresh['Always']['win'] and work['Request']['work']<work['Always']['work'])
    return dict(scores=totals,paired=pairs,decision=decisions)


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
    previous = pinned(args.base)
    old,records = previous['summary']['layouts'],previous['evidence']
    jobs = [(k,(old[k],records[k]) if k in old else None) for k in map(str,sum(GROUPS.values(),[]))]
    assert len(jobs)==192 and sum(row is not None for _,row in jobs)==96
    layouts,logs,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,(seed,layout,history,cpu) in enumerate(pool.map(run,jobs),1):
            layouts[seed],logs[seed],times[seed] = layout,history,cpu
            if i%16==0:
                print(i,'of',len(jobs),'layouts complete')
    summary = dict(groups=GROUPS,fields=FIELDS,arms=ARMS,parts=PARTS,weight=WEIGHT,layouts=layouts,**aggregate(layouts))
    content = c109.encode(summary)
    page = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@',content)
    args.out.mkdir(parents=True)
    hashes = []
    for filename,data in [('summary.json',content),('evidence.json',c109.encode(logs)),
                          ('resources.json',c109.encode(times)),('comparison.html',page)]:
        buf = (data+'\n').encode()
        hashes.append(f'{sha256(buf).hexdigest()}  {filename}\n')
        (args.out/filename).write_bytes(buf)
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('Decisions',summary['decision'])


if __name__=='__main__':
    main()
