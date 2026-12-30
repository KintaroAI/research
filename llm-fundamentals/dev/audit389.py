"""F389. CPU audit of FIFO chronology, isolation, rankings and paired story effects."""
from pathlib import Path
import re
import sys

import numpy as np

import audit360
import audit370
import audit376
import audit380
import audit386
from audit257 import digest,load
from audit325 import equal_summary
from audit329 import arrays
import streambank_plan as panel

SPEC = panel.SPEC
eq = np.testing.assert_array_equal
near = audit380.near
METHODS = dict(Two=2,Four=4,Rare2=2,Rare4=4,Joint4=4,Initial4=4)


def materials(p,pilot):
    source = {k:arrays(p[k]/'panel.npz') for k in (376,386)}
    a,b = (0,256) if pilot else (256,None)
    n = 480 if pilot else 43008
    affected = source[386]['active']
    used = {bytes(x[start:start+64]) for x in affected for start in [0,64,96]}
    assert len(used)==12288
    pool = np.concatenate([source[i]['fill'][a:b] for i in (376,386)])
    perm = np.random.default_rng(3892 if pilot else 3891).permutation(len(pool))
    chosen = []
    for ix in perm:
        key = bytes(pool[ix])
        if key not in used:
            chosen.append(ix)
            used.add(key)
        if len(chosen)==n:
            break
    assert len(chosen)==n
    return affected[a:b],pool[chosen],np.array(chosen)


def reconstruct(pilot):
    n,total,step = (256,384,16) if pilot else (3840,24576,3072)
    rng = np.random.default_rng(3892 if pilot else 3891)
    ids = rng.permutation(n)
    meta = np.zeros((n,4),dtype=int)
    incoming = [[[],[]] for _ in range(6)]
    due = [[] for _ in range(6)]
    for ordinal,entry in enumerate(ids):
        w,offset = divmod(ordinal,n//4)
        b,offset = divmod(offset,n//8)
        delayed,local = divmod(offset,n//16)
        meta[entry] = w,b,delayed*2,local%3
        incoming[w][b].append(int(entry))
        due[w+delayed*2].append(int(entry))
    next_id = n+total
    banks = [list(range(n,next_id)),list(range(n,next_id))]
    frames = []
    for w in range(6):
        for j in (0,1):
            ids = incoming[w][j]+list(range(next_id,next_id+step))
            for k in rng.permutation(ids):
                banks[j].append(int(k))
            banks[j] = banks[j][-total:]
        next_id += step
        ask = np.array([rng.permutation(sorted(due[w])) for _ in (0,1)])
        frames.append((np.array(banks),ask))
    return meta,frames


def verify_schedule(meta,frames,active,fill,pilot):
    n = len(active)
    expected,layout = reconstruct(pilot)
    eq(meta,expected)
    for r in (0,1,2):
        offsets = np.array([0,32,96])[(meta[:,3]+r)%3]
        yes,no = [],[]
        for w,((banks,queries),frame) in enumerate(zip(layout,frames,strict=True)):
            eq(frame['query'],queries)
            eq(frame['live'][frame['bank']],banks)
            eq(frame['live'],np.unique(banks))
            for b,ids in enumerate(banks):
                assert len(np.unique(ids))==len(ids)
                index = set(ids)
                for i in queries[b]:
                    assert meta[i,0]+meta[i,2]==w
                    assert (i in index)==(meta[i,1]==b)
                    (yes if i in index else no).append(i)
                if not pilot:
                    counts = np.bincount((meta[queries[b],3]+r)%3)
                    eq(counts,np.full(3,len(queries[b])//3))
            current,x = panel.materialize(active,fill,meta,frame,r)
            truth = np.stack([active[i,96-offsets[i]:160-offsets[i]] if i<n else fill[i-n]
                              for i in frame['live']])
            eq(current,truth)
            eq(x,active[queries.flatten(),160:256])
        eq(np.sort(yes),np.arange(n))
        eq(np.sort(no),np.arange(n))


def qualify(p):
    documents = set()
    for k in (376,386):
        source = load(p[k]/'source.json')
        assert source['panel']==digest(p[k]/'panel.npz') and source['rows']==digest(p[k]/'rows.json')
        for group in load(p[k]/'rows.json').values():
            for row in group:
                assert row['doc'] not in documents
                documents.add(row['doc'])
    assert len(documents)==54016
    # Earlier source audits check every original window and every candidate offset against training.
    prior = audit376.qualify(p[376],p)
    newer = audit386.qualify(p[386],p)
    used = set()
    for pilot in (True,False):
        data = materials(p,pilot)
        active,fill,indices = data
        for a,b in zip(data,panel.sources(p,pilot),strict=True):
            eq(a,b)
        current = set(map(bytes,fill))
        assert len(current)==len(indices) and current.isdisjoint(used)
        used |= current
        schedule = panel.schedule(pilot)
        verify_schedule(*schedule,active,fill,pilot)
    return dict(docs=len(documents),f376=prior,f386=newer,distractors=len(used))


def addresses(bank,queries):
    mapping = {entry:i for i,entry in enumerate(bank)}
    return np.array([mapping.get(x,-1) for x in queries])


def pins(out,data,cache):
    p = audit386.source(data/'exp_00386/001_confirm',data,cache)
    p[386] = data/'exp_00386/001_confirm'
    old = panel.archive(p[386])
    saved = load(out/'verified.json')
    assert saved==load(out/'scores.json') and saved.pop('setup')==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['rules']==old['rules'] and cfg['frozen']==old['frozen'] and cfg['f386']==panel.F386
    assert cfg['spec_sha256']==digest(SPEC)
    spec = load(SPEC)
    for gate,row in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['limit']==row['value']==0 and row['count']>=gate['min_count']
    for name,h in cfg['code'].items():
        assert digest(panel.HERE/(name+'.py'))==h
    raw = saved.pop('raw')
    assert len(raw)==38
    for k,h in raw.items():
        assert digest(out/(k+'.npz'))==h
    costs = cfg['pilot']
    assert all(a-max(b,c)>=.02 for a,b,c in zip(costs['suffix'],costs['located'],costs['full'],strict=True))
    audit386.calibrated(p,old)
    assert cfg['qualification']==qualify(p)
    return p,cfg['rules'],saved


def check_retrieval(z,model,letters,stored,q):
    sims = {}
    for k,a,b in [('Joint4','keys','q'),('Initial4','initial','initial-q')]:
        records = audit370.compare_key(model[k],stored,z[a])
        ask = audit370.compare_key(model[k],q,z[b])
        sims[k] = records,ask
    x,y = sims['Joint4']
    for j,ix in enumerate(z['bank']):
        part = slice(len(q)//2*j,len(q)//2*(j+1))
        first,usage,info = audit360.lexical(stored[ix],q[part],letters)
        eq(z['rare'][j],first)
        eq(z['used'][j],usage)
        eq(z['info'][j],info)
        eq(z['tree'][j],audit376.branch(z,'W64',x[ix],y[part],j))
    used = z['used'].reshape(-1,5)
    scored = used[:,3]+used[:,4]
    assert used[:,2].max()<=240 and scored.min()>=4
    budget = dict(nodes=1022,leaves=192,lexical=z['info'],visits=used[:,2].mean(),
                  maximum=used[:,2].max(),scored=scored.mean(),high=scored.max(),fills=np.count_nonzero(used[:,4]))
    return sims,budget


def decisions(z,reads,keys,rules,actual,yes,no,row,positions):
    size = len(actual)
    suffix = reads['suffix']
    for tag,k in METHODS.items():
        source = 'Four' if tag in keys else tag
        costs = z[source+'-observed']
        assert costs.shape==(size,k,96) and np.isfinite(costs).all()
        rank,signal = audit386.price_inputs(costs,z['reference'])
        eq(rank,z[tag+'-rank'])
        shortlist = z['rare' if 'Rare' in tag else 'tree'].reshape(-1,4)
        ix = np.arange(size)
        if tag in keys:
            stored,query = keys[tag]
            address = z['bank'][ix[:,None]//(size//2),shortlist]
            sim = (stored[address]*query[:,None,:]).sum(2)
            score = sim[ix,rank]
            sim[ix,rank] = -np.inf
            signal = np.column_stack((signal,score,score-sim.max(1)))
        near(z[tag+'-features'],signal)
        raw = audit386.apply(signal,rules[tag])
        near(raw,z[tag+'-score'])
        allow = raw>rules[tag]['threshold']
        eq(allow,z[tag+'-accepted'])
        forced = reads[source+'-forced']
        chosen = forced.copy()
        chosen[~allow] = suffix[~allow]
        if tag not in keys:
            eq(chosen,reads[tag+'-direct'])
        correct = shortlist[ix,rank]==actual
        covered = (shortlist[:,:k]==actual[:,None]).sum(1)
        assert covered.max()<=1 and covered[no].sum()==0
        gain = suffix.mean(1)-chosen.mean(1)
        current = dict(covered=covered[yes],winner=correct[yes],correct=correct[yes]&allow[yes],
                       false=~correct[yes]&allow[yes],missing=allow[no],saved=gain[yes],harm=-gain[no],
                       forced=(suffix.mean(1)-forced.mean(1))[yes])
        for field,v in current.items():
            near(row[tag+'-'+field],v)
        checks = size*((95+127+159)*k+63+95)
        positions[tag]['accepted'] += int(allow.sum())
        positions[tag]['logical'] += int(checks+191*allow.sum()+127*(~allow).sum())
        positions[tag]['physical'] += int(checks+32*(191*np.ceil(allow.sum()/32)+127*np.ceil((~allow).sum()/32)))


def replay(out,p,rules):
    a,f,indices = materials(p,False)
    meta,waves = reconstruct(False)
    schedule = arrays(out/'schedule.npz')
    eq(schedule['meta'],meta)
    eq(schedule['distractors'],indices)
    table = arrays(out/'table.npz')
    models = {k:audit380.load_keys(p,step) for k,step in [('Joint4',4096),('Initial4',0)]}
    letters = [re.search(rb'[A-Za-z]',bytes.fromhex(x)) is not None for x in load(p[257]/'pieces.json')]
    usage = []
    count = np.zeros((3,3840),int)
    positions = {tag:dict(logical=0,physical=0,accepted=0) for tag in METHODS}
    for r in (0,1,2):
        for w,(banks,ask) in enumerate(waves):
            z = arrays(out/f'r{r}-w{w}-choices.npz')
            reads = arrays(out/f'r{r}-w{w}-reads.npz')
            eq(z['query'],ask)
            eq(z['live'],np.unique(banks))
            eq(z['live'][z['bank']],banks)
            ids = ask.flatten()
            actual = np.concatenate([addresses(b,u) for b,u in zip(banks,ask,strict=True)])
            yes = np.flatnonzero(actual>=0)
            no = np.array([np.flatnonzero((ids==v)&(actual<0))[0] for v in ids[yes]])
            eq(np.sort(ids[yes]),np.sort(ids[no]))
            q = ids[yes]
            g = (meta[q,3]+r)%3
            count[g,q] += 1
            row = {k:v[g,q] for k,v in table.items()}
            eq(row['id'],q)
            eq(row['gap'],np.array([0,32,96])[g])
            eq(row['age'],24575-actual[yes])
            eq(row['delay'],meta[q,2])
            for key in ('suffix','located','full'):
                eq(reads[key][yes],reads[key][no])
                near(row[key],reads[key][yes].mean(1))
            start = np.array([96,64,0])[(meta[:,3]+r)%3]
            stored = np.stack([a[i,start[i]:start[i]+64] if i<3840 else f[i-3840] for i in z['live']])
            sims,budget = check_retrieval(z,models,letters,stored,a[ids,160:256])
            usage.append(budget)
            decisions(z,reads,sims,rules,actual,yes,no,row,positions)
            print('CPU matched rotation',r,'wave',w,flush=True)
    eq(count,np.ones_like(count))
    for k in ('suffix','full','age','delay'):
        eq(table[k][0],table[k][1])
        eq(table[k][0],table[k][2])
    return table,positions,usage


def indicators(fields,ix):
    result = {}
    for tag,k in METHODS.items():
        z = {name[len(tag)+1:]:v[ix] for name,v in fields.items() if name.startswith(tag+'-')}
        item = {key:v.mean() if key in ('forced','saved','harm') else v.sum() for key,v in z.items()}
        accepted = item['correct']+item['false']+item['missing']
        size = 2*len(z['covered'])
        item['positions'] = size*(k*381+158)+accepted*191+(size-accepted)*127
        result[tag] = item
    return result


def report(table,positions,usage):
    # Recompute intervals by sampling complete stories directly in small blocks.
    panels,conditions = {},[]
    for index,gap in enumerate((0,32,96)):
        t = {k:v[index] for k,v in table.items()}
        effects = {}
        measurements = []
        def register(x):
            slot = dict(estimate=x.mean())
            measurements.append((slot,x))
            return slot
        for tag in METHODS:
            effects[tag] = {k:register(t[tag+'-'+k]) for k in ('saved','harm')}
        effects['floor'] = register(t['Two-saved']-t['Four-saved']*.85)
        for label in ('Two-Four','Two-Rare2','Four-Rare4','Joint4-Four','Joint4-Initial4'):
            a,b = label.split('-')
            effects[label] = {}
            for k in ('covered','saved','harm'):
                effects[label][k] = register(1.*t[a+'-'+k]-t[b+'-'+k])
        rng = np.random.default_rng(3893)
        data = np.column_stack([x for _,x in measurements])
        means = np.empty((5000,data.shape[1]))
        for i in range(0,len(means),50):
            rows = rng.integers(3840,size=(50,3840))
            means[i:i+50] = data[rows].mean(1)
        low,high = np.percentile(means,[2.5,97.5],axis=0)
        for j,(slot,_) in enumerate(measurements):
            slot['ci95'] = [low[j],high[j]]
        a,b = effects['Two']['saved'],effects['Two']['harm']
        points = a['estimate']>=.010 and b['estimate']<.005
        passes = a['ci95'][0]>0 and b['ci95'][1]<.005
        state = 'negative' if not points else ('success' if passes else 'inconclusive')
        conditions.append(state)
        panels[str(gap)] = dict(status=state,refs={k:t[k].mean() for k in ['full','suffix','located']},
                effects=effects,methods=indicators(t,slice(None)),
                delay={str(d):indicators(t,t['delay']==d) for d in (0,2)})
    overall = min(conditions,key=['negative','inconclusive','success'].index)
    age = {}
    for d in (0,2):
        ages = table['age'][0,table['delay'][0]==d]
        assert len(ages)==1920 and ages.min()>=3072*d
        age[str(d)] = dict(minimum=ages.min(),maximum=ages.max(),mean=ages.mean(),
                           last2=np.count_nonzero(ages<2),last4=np.count_nonzero(ages<4))
    return dict(decision=overall,gaps=panels,age=age,positions=positions,budgets=usage)


def compare(saved,expected):
    # Each wave has its own nested search counters. Check them one at a time.
    a,b = saved.copy(),expected.copy()
    for x,y in zip(a.pop('budgets'),b.pop('budgets'),strict=True):
        equal_summary(x,y)
    equal_summary(a,b)


def main(out,data,cache):
    p,rules,saved = pins(out,data,cache)
    report_data = replay(out,p,rules)
    expected = report(*report_data)
    compare(saved,expected)
    timing = load(out/'timings.json')
    assert len(timing)==18
    for step in timing:
        assert min(step['static'].values())>0
        for k in ('Two','Four','Rare2','Rare4'):
            item = step[k]
            assert min(item.values())>0
            near(item['total'],sum(v for k,v in item.items() if k not in ('forced','total')))
    print('Independent CPU decision',expected['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
