"""C79 self-review via signed histograms and direct four-bit targets."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_frozen_messages as staged
from check_frozen_messages import check,prev,forecasts

SEEDS = ('7401','7402','7901','7902')
LAYERS = ('Bottom','Learned','Lower','Concurrent','Oracle')
END = {'Staged':('Learned','Bottom',1024),
       'Concurrent1024':('Concurrent','Lower',1024),'Oracle1024':('Oracle',None,1024),
       'Concurrent2048':('Concurrent','Lower',2048),'Oracle2048':('Oracle',None,2048)}
PINS = {'summary':'4bd08ae5ef9005fb9f32f6202b8afeea48ea366b6d6acb188e80c3233781079b',
        'evidence':'397f47e0a5ad1bce9671aa6eae2395187a0923354a52af54596d6720abcd6d9e'}
N = range(8)


def reconstruct(seed,item):
    samples = staged.reconstruct(seed,item)
    first = samples['practice']['Bottom']
    signals = item['mapping']
    index = [signals.index(k) for k in range(24)]
    rng = Random('concurrent-fill-'+seed)
    noise = [[rng.randrange(2) for _ in range(16)] for t in range(1024)]
    assert noise==[list(map(int,r)) for r in item['extras']]
    layout = item['layout']
    second = [list(map(int,r)) for r in item['sources']['practice']]
    lower = [r[:24] for r in first]+[r[:24] for r in second]
    assert not set(map(tuple,lower)) & {tuple(r[:24]) for k in ('donor','recipient') for r in samples[k]['Bottom']}
    live = {'Bottom':first,'Learned':samples['practice']['Learned'],'Concurrent':[],'Lower':[],'Oracle':[]}
    for t,(x,extra) in enumerate(zip(lower,noise+[r[48:] for r in second],strict=True)):
        def target(n):
            return [sum(x[layout[(j+h)%8]] for h in range(n))%2 for j in N]
        bottom = target(2)
        live['Lower'].append(x+bottom)
        # Derive each message from the paid pre-update table, never from the answer.
        leaders = [[h[t][0][0],*h[t][1:]] for h in item['records']['Lower']['trace']]
        sent = forecasts(leaders,x)
        for key,msg in [('Oracle',bottom),('Concurrent',sent)]:
            live[key].append([(msg+extra)[p] for p in index]+target(4))
    assert live['Concurrent']==[list(map(int,r)) for r in item['messages']]
    assert item['records']['Bottom']['trace']==[h[:1024] for h in item['records']['Lower']['trace']]
    return live,samples


def replay(rec,rows,initial,j,slots,span,details):
    bank = {k:prev.Ballot() for k in check.bank_ids(initial)}
    sign = scans = 0
    alarm = None
    made = len(bank)
    pair = sorted([slots[j],slots[(j+span)%8]])
    assert details['pair']==pair and len(details['blocks'])*128==len(rows)
    wanted = check.PAIRS.index(tuple(pair))
    outcomes = []
    bad = 0
    for t,(r,actual) in enumerate(zip(rows,rec['trace'][j],strict=True),1):
        lead = max(bank,key=lambda i:bank[i].priority)
        rival = min((i for i in bank if i!=lead),key=lambda i:bank[i].age)
        c = bank[lead]
        state = [lead,c.votes(),not c.priority[0],int(sign>0)]
        assert actual==[[lead,rival],*state[1:]]
        event = prev.audit.score(state,r,j)
        outcomes.append(event)
        if event[0] and not alarm:
            scans += 1
            if c.age>=32 and min(c.costs)==0 and all(c.margin):
                alarm = dict(scene=t,seen=c.age,leader=lead)
        answer = r[j+24]
        sign += 2*answer-1
        for i in (lead,rival):
            a,b = check.PAIRS[i]
            bank[i].update(2*r[a]+r[b],answer)
        bad += int((r[pair[0]]!=r[pair[1]])!=answer)
        if t%128:
            continue
        top = max(bank,key=lambda i:bank[i].priority)
        v = bank[top].votes()
        votes = None
        if wanted in bank:
            hist = bank[wanted]
            wrong = sum(n for (h,y),n in hist.hist.items() if y!=int(h in (1,2)))
            votes = dict(age=hist.age,wrong=wrong,loss=min(hist.costs),table=hist.votes(),
                         demoted=not hist.priority[0])
        block = details['blocks'][t//128-1]
        assert block==dict(votes=votes,bad=bad,leader=top,table=v,errors=sum(o[0] for o in outcomes[-128:]),
                           exact=top==wanted and v=='0110',test=block['test'])
        bad = 0
        if t==len(rows):
            break
        stage = rec['stages'][str(t)]
        prev.check_state(bank,j,sign,stage['before'])
        scores = prev.ranking(rows[:t],j)
        assert stage['scores'][j]==scores
        d = rec['decisions'][str(t)][j] if t>128 else None
        keep = prev.relist(bank,scores['Adjusted'],'Support',d)
        assert keep==stage['links'][j]
        assert stage['sender_bins']==(0 if t==len(rows)-128 else 192)
        ids = check.bank_ids(keep)
        made += len(set(ids)-bank.keys())
        bank = {i:bank.get(i,prev.Ballot()) for i in ids}
        assert len(bank)==stage['pairs']==6
        prev.check_state(bank,j,sign,stage['after'])
    assert rec['alarms'][j]==alarm
    prev.check_state(bank,j,sign,rec['end'])
    return outcomes,scans,made


def leaders(rec,t):
    if len(rec['trace'][0])==t:
        return rec['end']['leaders']
    return rec['stages'][str(t)]['before']['leaders']


def messages(item,samples,key,low):
    scene = samples[key]
    if low is None:
        return scene['Oracle']
    prepared = []
    for raw,truth in zip(scene['Bottom'],scene['Oracle'],strict=True):
        row = truth.copy()
        for p,b in zip(item['mapping'][:8],forecasts(low,raw),strict=True):
            row[p] = b
        prepared.append(row)
    return prepared


def evaluate(seed,results,item,resources):
    rows,samples = reconstruct(seed,item)
    recs = item['records']
    profiles = results['profiles']
    assert set(recs)==set(profiles)==set(LAYERS)
    assert set(resources)=={'Bottom','Learned','simultaneous'}
    assert all(0<r['seconds']<float('inf') for r in resources.values())
    live,final = {},{}
    allocated = Counter()
    counts = Counter()
    for layer in LAYERS:
        bottom = layer in ('Bottom','Lower')
        initial,slots = (item['initial'],item['layout']) if bottom else (item['upper'],item['mapping'])
        rec = recs[layer]
        stat = profiles[layer]
        length = len(rows[layer])
        dates = list(map(str,range(128,length,128)))
        assert set(rec['stages'])==set(dates) and set(rec['decisions'])==set(dates[1:])
        assert len(rec['trace'])==len(stat['receivers'])==len(rec['alarms'])==8
        outcomes,scans,made = zip(*(replay(rec,rows[layer],initial[j],j,slots,1 if bottom else 2,
                    stat['receivers'][j]) for j in N),strict=True)
        live[layer] = outcomes
        assert rec['budget']==dict(peak=6,calls=16*length,counts=(length-128)*192,
                   sorts=len(dates)*8,scans=sum(scans),cleared_bins=0,cleared_pairs=0)
        if length==1024:
            assert resources[layer]['peak']==48 and resources[layer]['support']==48
            assert resources[layer]['created']==sum(made) and resources[layer]['history_time']==49152
        else:
            allocated['simultaneous'] += sum(made)
        counts.update(calls=length*16,live=length*8)
        assert len(stat['blocks'])==length//128
        for n,block in enumerate(stat['blocks']):
            t = (n+1)*128
            assert block['t']==t
            prev.audit.check_totals(block['live'],[q for h in outcomes for q in h[t-128:t]])
            if bottom:
                batch = samples['recipient']['Bottom']
            else:
                low = None if layer=='Oracle' else leaders(recs['Bottom'],1024) if layer=='Learned' else leaders(recs['Lower'],t)
                batch = messages(item,samples,'recipient',low)
            current = leaders(rec,t)
            events = [[prev.audit.score(current[j],r,j) for r in batch] for j in N]
            for j,h in enumerate(events):
                assert stat['receivers'][j]['blocks'][n]['test']==sum(u[0] for u in h)
            final[layer,t] = [q for h in events for q in h]
            prev.audit.check_totals(block['test'],final[layer,t])
            counts['frozen'] += 4096
    assert resources['simultaneous']['created']==allocated['simultaneous'] and resources['simultaneous']['peak']==144
    assert set(results['endpoints'])==set(item['swaps'])==set(END)
    assert results['agreement']==[sum(a[p]==b[p] for a,b in zip(rows['Concurrent'][1024:],rows['Learned'],strict=True))
                                  for p in item['mapping'][:8]]
    events = {}
    limits = {}
    for key,(layer,low,t) in END.items():
        s = results['endpoints'][key]
        late = [o for h in live[layer] for o in h[t-512:t]]
        prev.audit.check_totals(s['late'],late)
        prev.audit.check_totals(s['final'],final[layer,t])
        events[key] = late,final[layer,t]
        signal = leaders(recs[low],t) if low else None
        states = leaders(recs[layer],t)
        def exact(j,order,guesses,step):
            k,bits,*_ = guesses[j]
            return set(check.PAIRS[k])=={order[j],order[(j+step)%8]} and bits=='0110'
        lower = [low is None or exact(j,item['layout'],signal,1) for j in N]
        upper = [exact(j,item['mapping'],states,2) for j in N]
        paths = [upper[j] and lower[j] and lower[(j+2)%8] for j in N]
        assert s['paths']==paths and s['bottom']==(sum(lower) if low else None)
        data = dict(records={key:dict(end=dict(leaders=states))},mapping=item['mapping'],swaps=item['swaps'])
        data_sets = {k:{key:messages(item,samples,k,signal)} for k in ('recipient','donor')}
        detail = []
        for j in N:
            detail.append(dict(test=sum(x[0] for x in final[layer,t][512*j:512*(j+1)]),swaps=s['receivers'][j]))
        staged.swaps(key,data,data_sets,dict(receivers=detail,swaps=s['swaps']))
        counts['interventions'] += 12288
        q = s['swaps']
        limits[key] = dict(late=s['late']['errors']<=819,final=s['final']['errors']<=614,
              enough=q['conflicts']>=1800,switch=q['joint']>=q['conflicts']-q['conflicts']//5,
              noise=q['noise_flips']<=409,lower=sum(lower)>=7,exact=sum(paths)>=6)
    assert len(results['comparisons'])==3
    for x,y in [('Concurrent2048','Staged'),('Concurrent1024','Oracle1024'),('Concurrent2048','Oracle2048')]:
        diffs = results['comparisons'][x+'-'+y]
        for k in ('late','strict','final'):
            ix = int(k=='final')
            pairs = Counter((a[0],b[0]) for a,b in zip(events[x][ix],events[y][ix],strict=True)
                            if k!='strict' or a[1]+b[1]==0)
            assert diffs[k]==dict(n=pairs.total(),saved=pairs[0,1],lost=pairs[1,0],
                              errors=pairs[1,1]+pairs[1,0],reference=pairs[1,1]+pairs[0,1])
    clocks = {}
    for clock in ['1024','2048']:
        key = 'Concurrent'+clock
        refs = ['Staged','Oracle'+clock]
        success = all(all(limits[r].values()) for r in refs)
        close = all(sum(v[0] for v in events[key][i])<=409+sum(w[0] for w in events[r][i])
                    for r in refs for i in (0,1))
        clocks[clock] = dict(references=success,close=close,passed=close and success and all(limits[key].values()))
    assert results['decision']==dict(clocks=clocks,checks=limits)
    return counts


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    args = parser.parse_args()
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        data = (args.out/name).read_bytes()
        assert sha256(data).hexdigest()==digest and name not in files
        files[name] = json.loads(data) if name.endswith('.json') else data.decode()
    assert set(files)=={'summary.json','evidence.json','resources.json','comparison.html'}
    report,items,costs = (files[k+'.json'] for k in ('summary','evidence','resources'))
    viewer = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=',1)[1])[0]
    assert set(report)==set(items)==set(costs)==set(viewer)==set(SEEDS)
    for stem,digest in PINS.items():
        blob = (args.base/(stem+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        older = json.loads(blob)
        for seed in SEEDS[:2]:
            data = items[seed]
            if stem=='evidence':
                assert all(data[k]==older[seed][k] for k in ('layout','mapping','initial','upper','lower','sources','before'))
                assert all(data['records'][k]==older[seed]['records'][k] for k in ('Bottom','Learned'))
                assert data['swaps']['Staged']==older[seed]['swaps']['Learned']
            else:
                for k in ('late','final','swaps','paths'):
                    assert report[seed]['endpoints']['Staged'][k]==older[seed]['stats']['Learned'][k]
    total = Counter()
    for seed in SEEDS:
        total.update(evaluate(seed,report[seed],items[seed],costs[seed]))
        assert viewer[seed]==dict(report=report[seed],layout=items[seed]['layout'],mapping=items[seed]['mapping'])
        print(seed,'verified lower forecasts, slots, both layers, swaps, clocks and viewer',flush=True)
    print('Verified C74 anchors, decisions and budgets',dict(total))


if __name__=='__main__':
    main()
