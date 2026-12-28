"""C105 self-review. Reconstruct every packet, constraint, forecast and intervention."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from random import Random

import check_hidden_logic as prior

R = range(8)
SUBSETS = dict(reused=list(range(10101,10125)),fresh=list(range(10501,10525)))
METHODS = {m:[m] for m in ('Visible','All','Flips','Known','Direct','Late')}
METHODS.update(Offset=['Offset1','Offset2','Offset3'], Draw=['Draw1','Draw2','Draw3'])
ARMS = [m for values in METHODS.values() for m in values]
RAW = ('Direct','Late')
CATALOG = lru_cache(maxsize=1)(prior.catalog)
STEPS = (64,128,256,384,512)
PREFIX = (640,768,896,1024)
EDGE = {'01':0,'02':1,'13':2,'23':3}
TABLES = ('1000','0111','0100','1011','0010','1101','0001','1110')
FUNCTIONS = ['0001','0010','0100','0110','0111']
STANDARD = dict(summary='b6e19ce539253bf93e8b79d8c8e479b3b11c4c995fc38d4e7f8b6062f6c4b8cf',
                evidence='a4df0319703423fe70e69952c90b823a6539e3b7bc5cd48129b4b09623e0acd3')


def index(x,route):
    return int(''.join(x[j] for j in route),2)


def world(seed,stream):
    assert len(stream)==2048 and len(set(stream[1024:]))==1024
    assert set(stream[:1024]).isdisjoint(stream[1024:])
    rng = Random('walk-'+seed)
    ring = rng.sample(range(24),24)[:8]
    for _ in R:
        rng.randrange(2)
    for _ in R:
        rng.sample(range(24),4)
    seen = set()
    for i,x in enumerate(stream):
        if 1<=i<1024:
            position = rng.randrange(24)
            predicted = f'{int(stream[i-1],2)^(1<<(23-position)):024b}'
        else:
            predicted = None
            while predicted is None or predicted in seen:
                predicted = ''.join(str(rng.randrange(2)) for _ in range(24))
        assert x==predicted
        seen.add(x)
        for _ in range(16):
            rng.randrange(2)
    pairs = [list(pair) for pair in zip(ring,ring[1:]+ring[:1])]
    order = Random('addresses-'+seed).sample(R,k=8)
    routes = [[j,(j+2)%8] for j in order]
    quartets = [pairs[u]+pairs[v] for u,v in routes]
    teaches = [min(order.index(j),order.index((j-2)%8)) for j in R]
    partners = [sum(routes[t])-j for j,t in enumerate(teaches)]
    wires = dict(pairs=pairs,routes=routes,quartets=quartets,teachers=teaches,partners=partners)
    gen = Random('logic-'+seed)
    low = [TABLES[gen.randrange(8)] for _ in R]
    gates = Random('visible-'+seed).sample(TABLES,k=8)
    return wires,dict(lower=low,gates=gates),ring,order


def answers(wires,secret,raw):
    inputs = [[index(x,p) for p in wires['pairs']] for x in raw]
    low = [''.join(secret['lower'][j][pattern] for j,pattern in enumerate(row)) for row in inputs]
    y = [''.join(secret['gates'][r][index(z,v)] for r,v in enumerate(wires['routes'])) for z in low]
    return inputs,low,y


def all_matches(rows):
    # Enumerate 5 x 5 sender pairs and 16 upper tables against the observed rows.
    possible = set()
    for f,g in product(FUNCTIONS, repeat=2):
        pairs = [(int(f[a]+g[b],2),desired) for a,b,desired in rows]
        if any(all(t[k]==y for k,y in pairs) for t in (f'{v:04b}' for v in range(16))):
            possible.add(f)
    return sorted(possible)


def oracle(wires,secret,raw,facts):
    inputs,low,y = facts
    domains,enabled,possible,events = [],[],[],[]
    for r,(u,v) in enumerate(wires['routes']):
        g = secret['gates'][r]
        truth = ''.join(g[int(a+b,2)] for a,b in product(secret['lower'][u],secret['lower'][v]))
        bank = CATALOG()[truth]
        assert len(bank[0])==4 and all(len(row)%4==0 for row in bank)
        domains.append(dict(truth=truth,partitions=[len(z)//4 for z in bank]))
        assert all(truth[index(x,wires['quartets'][r])]==y[i][r] for i,x in enumerate(raw))
    for j,(r,k) in enumerate(zip(wires['teachers'],wires['partners'],strict=True)):
        g = secret['gates'][r]
        visible = []
        for i,b in enumerate(secret['lower'][k]):
            diff = g[int(b)]!=g[2+int(b)] if wires['routes'][r][0]==j else g[2*int(b)]!=g[2*int(b)+1]
            if diff:
                visible.append(i)
        enabled.append(visible)
        observed = {(inp[j],inp[k],y[t][r]) for t,inp in enumerate(inputs[:512])}
        possible.append(all_matches(observed))
        records = []
        for t in range(1,512):
            old,new = inputs[t-1][j],inputs[t][j]
            if old!=new:
                context = inputs[t][k]
                assert context==inputs[t-1][k]
                activated = int(low[t][j]!=low[t-1][j])
                changed = int(y[t][r]!=y[t-1][r])
                assert changed==int(activated and context in visible)
                records.append([t+1,old,new,context,changed,activated])
        events.append(records)
    return dict(domains=domains,compatible=possible,enabled=enabled,events=events)


def reconstruct(seed,j,method,initial,records):
    # First witness times make eligibility independent of any simulated learner state.
    when = {p:min((t for t,_,_,ctx,flip,_ in records if ctx==p and flip),default=513) for p in range(4)}
    offset = int(method[-1]) if method.startswith('Offset') else 0
    draw = method.startswith('Draw')
    mark = []
    chosen = []
    for t,a,b,p,flip,_ in records:
        witnessed = t>when[p^offset]
        if flip:
            signal = '+'
        elif draw:
            signal = '?' if t>min(when.values()) else '.'
        elif method=='All' or method not in ('Flips','Known') and witnessed:
            signal = '0'
        else:
            signal = '.'
        mark.append(signal)
        chosen.append((t,a,b,signal,witnessed))
    snapshots = {}
    for step in STEPS:
        sample = [(a,b,tag,ok) for t,a,b,tag,ok in chosen if t<=step]
        hits = [(a,b) for a,b,tag,_ in sample if tag=='+']
        negatives,pool = [0]*4,[0]*4 if draw else []
        count = 0
        for a,b,tag,ok in sample:
            e = EDGE[str(min(a,b))+str(max(a,b))]
            if tag=='0':
                negatives[e] += 1
            if tag=='?':
                pool[e] += 1
                count += int(ok)
        if draw:
            assert count<=sum(pool)
            random = Random('draw-'+seed+'-'+str(j)+'-'+method[-1])
            for ix in random.sample(range(sum(pool)),count):
                negatives[next(i for i,n in enumerate(accumulate(pool)) if ix<n)] += 1
        rules = [f for f in FUNCTIONS if f!='0110' or method!='Known']
        loss = []
        for f in rules:
            bad = sum(f[a]==f[b] for a,b in hits)
            bad += sum(negatives[i] for edge,i in EDGE.items() if f[int(edge[0])]!=f[int(edge[1])])
            loss.append(bad)
        table = min(zip(loss,rules))[1]
        if table[initial]=='1':
            table = table.translate(prior.FLIP)
        mask = sum(2**p for p in when if when[p]<=step)
        snapshots[str(step)] = dict(misses=loss,table=table,mask=mask,changes=len(hits),
                                    silence=negatives,pool=pool)
    return ''.join(mark),snapshots


def diagnostics(rule,true):
    false = sum(rule['silence'][i] for e,i in EDGE.items() if true[int(e[0])]!=true[int(e[1])])
    right = rule['table'] in (true,true.translate(prior.FLIP))
    scores = sorted(rule['misses'])
    return dict(right=int(right),tied=int(scores[0]==scores[1]),viable=int(scores[0]==0),
                unique=int(right and scores[0]==0<scores[1]),changes=rule['changes'],
                accepted=sum(rule['silence']),false=false)


def total(items):
    result = Counter()
    for q in items:
        result.update(q)
    return dict(result)


def budget(method,ref,snap):
    if method in RAW:
        reads = 8192 if method=='Direct' else 4096
        return dict(raw=4*reads,votes=reads,reports=8192,ticks=0,packets=0,reply_bits=0,
                    witnesses=0,list_checks=0,comparisons=0,random_draws=0,
                    calls=0,deliveries=0,entries=128,lookups=8)
    packets = sum(len(row) for row in ref['events'])
    hits = sum(f for row in ref['events'] for *_,f,_ in row)
    checks = packets-hits if method.startswith(('Visible','Offset')) else 0
    random = 0
    if method.startswith('Draw'):
        checks = sum(sum(z['pool']) for z in snap)
        random = sum(sum(z['silence']) for z in snap)
    lessons = hits+sum(sum(z['silence']) for z in snap)
    return dict(raw=8*1024*2+2*packets,votes=4096,reports=8192,ticks=4088,packets=packets,
                reply_bits=3*packets,witnesses=hits,list_checks=checks,
                comparisons=lessons*(4 if method=='Known' else 5),random_draws=random,
                calls=4096,deliveries=8192,entries=64,lookups=16)


def manipulate(sources,readout,wires,secret,facts,actual,layered):
    inputs,low,y = facts
    fields = dict(conflicts=0,joint=0,active=0,missed=0,excess=0,off_route=0)
    log = []
    if layered:
        def compute(z):
            return ''.join(t[index(z,p)] for t,p in zip(readout,wires['routes'],strict=True))
        for i in range(1024,1536):
            z = sources[i]
            recipient = actual[i-1024]
            other = compute(sources[i+512])
            substituted = [compute(f'{int(z,2)^(128>>j):08b}') for j in R]
            for r,(a,b) in enumerate(wires['routes']):
                if y[i][r]!=y[i+512][r]:
                    fields['conflicts']+=1
                    fields['joint']+=int(recipient[r]==y[i][r] and other[r]==y[i+512][r])
                bit = index(low[i],[a,b])
                for j,row in enumerate(substituted):
                    observed = row[r]!=recipient[r]
                    if j in (a,b):
                        correct = y[i][r]!=secret['gates'][r][bit^(2 if j==a else 1)]
                        fields['active'] += int(correct)
                        fields['missed'] += int(correct and not observed)
                        fields['excess'] += int(observed and not correct)
                    else:
                        fields['off_route'] += int(observed)
            log.append([z,other,*substituted])
    digest = sha256(json.dumps([actual,log],separators=(',',':')).encode()).hexdigest()
    return fields,digest


def audit_fit(seed,method,raw,wires,secret,ref,facts,record,stats):
    inputs,_,y = facts
    layered = method not in RAW
    lower,senders,packets,marks = {},[],[],[]
    classes = {'1':[],'3':[]}
    if layered:
        lower = {str(t):[] for t in STEPS}
        for j,ev in enumerate(ref['events']):
            packets.append([[t,flip,b] for t,_,_,b,flip,_ in ev])
            log,snaps = reconstruct(seed,j,method,inputs[0][j],ev)
            marks.append(log)
            for k,row in snaps.items():
                lower[k].append(row)
            m = diagnostics(row,secret['lower'][j])
            senders.append(row | m)
            classes[str(len(ref['enabled'][j]))].append(dict(count=1,**m))
        sources = [''.join(senders[j]['table'][v] for j,v in enumerate(row)) for row in inputs]
        routes = wires['routes']
    else:
        sources,routes = raw,wires['quartets']
    histories = dict(lower=lower,packets=packets,decisions=marks,
                     signals=sources[512:1024] if layered else [],upper={})
    assert all(histories[k]==record[k] for k in ('signals','packets','decisions','lower'))
    low_scores = {t:total(diagnostics(q,secret['lower'][j]) for j,q in enumerate(row))
                  for t,row in lower.items()}
    start = 0 if method=='Direct' else 512
    n = 4 if layered else 16
    predictions = [['0']*8 for _ in range(1024)]
    all_votes = []
    selectors = []
    for r,route in enumerate(routes):
        indices = [index(x,route) for x in sources]
        selectors.append(indices)
        yes,no = [0]*n,[0]*n
        for i in range(start,1024):
            k = indices[i]
            predictions[i][r] = '1' if yes[k]>no[k] else '0'
            if y[i][r]=='1':
                yes[k]+=1
            else:
                no[k]+=1
            if i+1 in PREFIX:
                rec = histories['upper'].setdefault(str(i+1),dict(tables=[],visits=[]))
                rec['tables'].append(''.join(str(int(a>b)) for a,b in zip(yes,no)))
                rec['visits'].append([a+b for a,b in zip(yes,no)])
        all_votes.append([a-b for a,b in zip(yes,no)])
    histories['guesses'] = list(map(''.join,predictions))
    histories['reports'] = [''.join('1' if a==b else '0' for a,b in zip(u,v)) for u,v in zip(predictions,y)]
    upper = {}
    for step,rec in histories['upper'].items():
        forecast = [''.join(rec['tables'][r][selectors[r][i]] for r in R) for i in range(1024,1536)]
        readers = []
        for r,table in enumerate(rec['tables']):
            full = min(rec['visits'][r])>0
            if layered:
                u,v = [senders[z]['table'] for z in routes[r]]
                fitted = ''.join(table[int(a+b,2)] for a,b in product(u,v))
            else:
                fitted = table
            right = fitted==ref['domains'][r]['truth']
            mistakes = sum(x[r]!=target[r] for x,target in zip(forecast,y[1024:1536],strict=True))
            readers.append(dict(table=table,solved=int(full and right),functional=int(right),full=int(full),
                                errors=mistakes,visits=rec['visits'][r],votes=all_votes[r]))
        panel = {k:sum(row[k] for row in readers) for k in ('full','functional','solved','errors')}
        panel['live'] = sum(8-z.count('1') for z in histories['reports'][:int(step)])
        upper[step] = panel
    effects,histories['probes'] = manipulate(sources,rec['tables'],wires,secret,facts,forecast,layered)
    assert histories==record, (seed,method,[k for k in histories if histories[k]!=record.get(k)])
    rebuilt = dict(senders=senders,readers=readers,lower=low_scores,upper=upper,
                   classes={k:total(v) for k,v in classes.items()},effects=effects,
                   costs=budget(method,ref,senders))
    assert rebuilt==stats, (seed,method,[k for k in rebuilt if rebuilt[k]!=stats.get(k)])
    if method=='Visible':
        assert all(q['viable'] and not q['false'] for q in senders)
    return rebuilt


def audit_layout(job):
    seed,archive,row,record = job
    raw = record['stream']
    wires,secret,ring,order = world(seed,raw)
    assert row['wires']==wires and row['secret']==secret
    if archive is not None:
        past,old = archive
        assert old==raw
        assert past['ring']==ring and past['order']==order
        assert [TABLES[c] for c in past['codes']]==secret['lower']
    facts = answers(wires,secret,raw)
    ref = oracle(wires,secret,raw,facts)
    assert ref==row['ref']
    assert set(record['records'])==set(row['stats'])==set(ARMS)
    for arm in ARMS:
        stats = audit_fit(seed,arm,raw,wires,secret,ref,facts,record['records'][arm],row['stats'][arm])
        if arm.startswith('Draw'):
            for step in map(str,STEPS):
                a,b = (record['records'][z]['lower'][step] for z in ('Visible',arm))
                assert [sum(x['silence']) for x in a]==[sum(x['silence']) for x in b]
            assert stats['costs']['comparisons']==row['stats']['Visible']['costs']['comparisons']
    return seed


def reduce_sums(rows):
    keys = set().union(*(r.keys() for r in rows))
    if not keys:
        return {}
    if all(isinstance(v,int) for row in rows for v in row.values()):
        return {k:sum(row.get(k,0) for row in rows) for k in keys}
    return {k:reduce_sums([r.get(k,{}) for r in rows]) for k in keys}


def combined(summary,records):
    assert summary['groups']==SUBSETS and summary['families']==METHODS
    assert set(records)==set(summary['layouts'])==set(map(str,sum(SUBSETS.values(),[])))
    decisions = {m:True for m in METHODS if m!='Visible'}
    for g,group in SUBSETS.items():
        trials = [summary['layouts'][str(k)]['stats'] for k in group]
        scores = {m:reduce_sums([{k:v for k,v in z[m].items() if k not in ('senders','readers')} for z in trials])
                  for m in ARMS}
        assert scores==summary['scores'][g]
        assert scores['Visible']['lower']['512']['false']==0
        for family in decisions:
            members = METHODS[family]
            measures = [('upper','1024','solved',1),('upper','1024','errors',-1)]
            if family not in RAW:
                measures.insert(0,('lower','512','right',1))
            records_per_metric = []
            for part,t,field,sign in measures:
                def delta(x):
                    return sign*sum(x['Visible'][part][t][field]-x[m][part][t][field] for m in members)
                values = list(map(delta,trials))
                diff = delta(scores)
                assert diff==sum(values)
                records_per_metric.append(dict(total=diff,better=sum(v>0 for v in values),worse=sum(v<0 for v in values),
                                               omit=all(diff-v>0 for v in values)))
            win = min(a['total'] for a in records_per_metric)>0
            stable = all(a['omit'] for a in records_per_metric)
            assert summary['paired'][g][family]==dict(metrics=records_per_metric,win=win,stable=stable)
            decisions[family] &= win
    decisions['complete'] = all(decisions[k] for k in ('All','Flips','Draw','Offset'))
    assert summary['decision']==decisions
    seen,tests,repeated = set(),set(),set()
    for rec in records.values():
        seen |= set(rec['stream'][:1024])
        batch = set(rec['stream'][1024:])
        repeated |= tests & batch
        tests |= batch
    assert summary['overlap']==dict(other_practice=len(seen & tests),other_probes=len(repeated))


def verify(base,out,jobs):
    legacy = {}
    for name,wanted in STANDARD.items():
        content = (base/(name+'.json')).read_bytes()
        assert sha256(content).hexdigest()==wanted
        legacy[name]=json.loads(content)
    paths = ['summary.json','evidence.json','resources.json','comparison.html']
    buffers = [(out/name).read_bytes() for name in paths]
    assert (out/'SHA256SUMS').read_text()==''.join(sha256(raw).hexdigest()+'  '+name+'\n'
                                                   for raw,name in zip(buffers,paths,strict=True))
    summary,records,times = map(json.loads,buffers[:3])
    template = Path(__file__).with_name('visible_changes.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert buffers[-1].decode()==template.replace('@SUMMARY@',buffers[0].decode().rstrip('\n'))+'\n'
    assert set(times)==set(records)
    combined(summary,records)
    work = []
    for seed,stream in records.items():
        prior_run = None
        if int(seed) in SUBSETS['reused']:
            prior_run = legacy['summary']['layouts'][seed],legacy['evidence'][seed]['stream']
        assert set(times[seed])==set(ARMS)
        for result in times[seed].values():
            assert set(result)=={'training','serving','diagnostics'} and min(result.values())>0
        work.append((seed,prior_run,summary['layouts'][seed],stream))
    with ProcessPoolExecutor(jobs) as pool:
        for i,_ in enumerate(pool.map(audit_layout,work),1):
            if i%6==0:
                print('Verified',i,'layouts and',i*len(ARMS),'fits')
    print('All transitions, forecasts, controls, costs, probes, decisions and viewer verified')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    verify(args.base,args.out,args.jobs)
