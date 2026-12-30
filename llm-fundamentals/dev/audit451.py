"""F451. Independent CPU reconstruction from fixed keys and accepted reader scores."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np

import audit386
import audit416
import audit443
import audit447
from audit257 import load,digest
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00439-subword-runs.json'
PIN = 'f48329ba9962e86bbc98b1cafd96bc2758a59c8f69cd15569ae73563abb36fdc'
ARMS = ('Static','Time','Chunks','Log','Align')
STOPS = [384*2**j for j in range(7)]
LIVE = [2,383,385,767,769,1151,1152,1153,24191,24192,24193,24575]
eq = np.testing.assert_array_equal
near = audit386.near


def validate(out,root):
    rep = root/'exp_00443/001_repfold'
    fixed = root/'exp_00447/001_padfold'
    ref,rule,data,model = audit443.validate(rep,root)
    _,old = audit447.validate(fixed,rep,ref,rule)
    x = load(out/'verified.json')
    setup = load(out/'setup.json')
    assert x==load(out/'scores.json') and x['setup']==digest(out/'setup.json')
    assert setup['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert setup['f447']==digest(fixed/'verified.json')==PIN
    for k in ('rule','frozen','device','pilot'):
        assert setup[k]==old[k]
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert len(x['raw'])==13
    for k,h in x['raw'].items():
        assert digest(out/(k+'.npz'))==h
    assert digest(out/'timings.json')==x['timing_sha']
    return x,rule,data,model,fixed


def blocks(chunks):
    """Unique expansion into digits one and two, ordered oldest first."""
    power = 384
    blocks = []
    while chunks:
        size = 1+(chunks%2==0)
        blocks.extend([power]*size)
        chunks = (chunks-size)//2
        power *= 2
    return list(reversed(blocks))


def pieces(n):
    start = 0
    for size in blocks(n//384):
        yield start,size
        start += size


def work(name,record,cost):
    static = name=='Static'
    entries = []
    levels = STOPS if static else range(384,24577,384)
    for n in levels:
        a = n//384
        if static:
            depth = 0
            writes = [n]
            bridge = target = 0
        else:
            eq(record['wave'+str(a)],list(pieces(n)))
            # Number of active pieces falls by one per collision.
            depth = len(blocks(a-1))+1-len(blocks(a))
            writes = [384]
            overhead = sum(-(-a//(1<<d)) for d in range(1,(a-1).bit_length()+1))
            bridge = overhead - sum(k//384-1 for k in blocks(a))
            if name in ('Time','Chunks'):
                bridge += depth
            else:
                writes.extend(384<<h for h in range(1,depth+1))
            target = sum(m*(m//3).bit_length()-m for m in blocks(a))*7
        partitions = writes if name in ('Log','Static') else ([] if name=='Time' else [384])
        split_rows = sum(m*((m//3).bit_length()-1) for m in partitions)
        projected = split_rows*7
        match = sum(m//6-1 for m in writes[1:]) if name=='Align' else 0
        splits = sum(m//3-1 for m in partitions)
        entries.append([len(writes),depth,sum(writes),splits,split_rows,projected,match,
                        sum(2*m//3-1 for m in writes),bridge,target,max(writes)])
    eq(entries,record['ledger'])
    fields = ['published','rebuilt','remapped','splits','split_rows','projected','align',
              'summaries','bridge','reset']
    table = np.array(entries)
    for j,k in enumerate(fields):
        assert table[:,j].sum()==cost[k]
    assert cost['largest']==table[:,-1].max() and cost['max_remap']==table[:,2].max()
    count = table[:,5]+table[:,6]
    assert cost['worst']==max(count) and cost['dots']==sum(count)
    assert cost['sort_groups']==6*cost['splits']
    assert cost['sort_elements']==6*cost['split_rows']
    if static:
        assert cost['once']==count[-1]
    meta = 8+7*(1+2*(4+8*128))
    used = 15+(0 if static else 7*1028)
    assert cost['space']==dict(text=6291456,keys=6291456,order=98304,nodes=4194048,
                               meta=meta,used_meta=used,total=16875264+meta)


def timings(path,rows):
    raw = load(path)
    assert len(raw)==2 and all(len(items)==3 for items in raw)
    def stats(x):
        x = sorted(x)
        assert len(x)==6 and x[0]>0
        return x[0],(x[2]+x[3])/2,x[-1]
    for k in ARMS:
        lines = [r[k] for bank in raw for r in bank]
        y = np.array([t['waves'] for t in lines])
        assert y.shape==(6,7 if k=='Static' else 64) and y.min()>0
        assert all(len(t['queries'])==7 for t in lines)
        near([stats(t['queries'][j] for t in lines) for j in range(7)],rows[k]['queries'])
        near(stats(y.sum(1)+[t['initial'] for t in lines]),rows[k]['total'])
        near(stats(y.max(1)),rows[k]['worst'])
        if k=='Static':
            near(stats(y[:,-1]),rows[k]['once'])
        else:
            near(stats(np.median(y,axis=1)),rows[k]['typical'])


def layers(keys,layout):
    """Sum from the actual descendants and follow unary parents on the right edge."""
    if not len(layout):
        return []
    t = keys[layout].sum(1)
    result = []
    while len(t)>1:
        result.append(audit416.unit(t).astype('f2'))
        if len(t)%2:
            t = np.vstack([t,np.zeros(128)])
        t = t.reshape(-1,2,128).sum(1)
    return result[::-1]


def layouts(keys):
    @lru_cache(None)
    def place(start,n):
        ids = np.arange(start,start+n)
        for d in range((n//3).bit_length()-1):
            for group in ids.reshape(1<<d,-1):
                i = np.sort(group)
                x = keys[i]
                a = x[(x@x.mean(0)).argmin()]
                b = x[(x@a).argmin()]
                for turn in range(5):
                    order = np.argsort(x@(b-a),kind='stable')
                    if turn<4:
                        c = x[order].reshape(2,-1,128).mean(1)
                        a,b = audit416.unit(c)
                group[:] = i[order]
        return ids.reshape(-1,3)

    @lru_cache(None)
    def align(start,n):
        if n==384:
            return place(start,n)
        m = n//2
        a,b = [align(i,m) for i in (start,start+m)]
        first,other = layers(keys,a),layers(keys,b)
        order = np.zeros(1,int)
        for x,y in zip(first,other,strict=True):
            # Compare the two possible assignments by total child similarity.
            u = x.astype('f8').reshape(-1,2,128)
            v = y.astype('f8').reshape(-1,2,128)[order]
            flip = (u*v).sum((1,2)) < (u*v[:,::-1]).sum((1,2))
            pair = np.stack([2*order,2*order+1],axis=1)
            pair[flip] = pair[flip,::-1]
            order = pair.flatten()
        return np.stack((a,b[order]),axis=1).reshape(-1,3)

    def build(n,kind):
        m = n//384*384
        if kind=='Time' or not m:
            return np.arange(m).reshape(-1,3)
        if kind=='Static':
            return place(0,m)
        if kind=='Chunks':
            return np.vstack([place(i,384) for i in range(0,m,384)])
        proc = align if kind=='Align' else place
        return np.vstack([proc(i,width) for i,width in pieces(m)])
    return build


def route(raw,queries,layout,tree,n):
    """Independent one-based heap descent and explicit tie breaks by append offset."""
    live = np.ones((len(queries),1),'<i4')
    path = []
    for i,layer in enumerate(tree,1):
        kids = np.repeat(live*2,2,axis=1)
        kids[:,1::2] += 1
        offset = kids-(1<<i)
        masked = offset>=len(layer)
        offset[masked] = 0
        scores = []
        for j in range(0,len(queries),32):
            p = slice(j,j+32)
            scores.append((queries[p,None]*layer[offset[p]]).sum(-1))
        z = np.vstack(scores)
        z[masked] = -np.inf
        ids = np.argsort(-z,kind='stable')[:,:min(len(layer),64)]
        live = np.take_along_axis(kids,ids,axis=1)
        kids[masked] = -1
        path.append(kids)
    traces = np.hstack(path) if path else np.empty((len(queries),0),'<i4')
    tail = np.tile(np.arange(layout.size,n),(len(queries),1))
    if len(tree):
        chunk = layout[live-(1<<len(tree))].reshape(len(queries),-1)
        choices = np.hstack([chunk,tail])
    else:
        choices = tail
    top = []
    for i in range(0,len(queries),32):
        p = slice(i,i+32)
        ids = np.sort(choices[p])
        assert np.all(np.diff(ids)>0) and ids.min()>=0 and ids.max()<n
        score = (queries[p,None]*raw[ids]).sum(-1)
        top.append(np.take_along_axis(ids,np.argsort(-score,kind='stable')[:,:2],axis=1))
    return traces,choices,np.vstack(top)


def recount(x,name,record,build,packet,y,steps):
    raw = packet['key']
    keys = audit416.unit(raw)
    queries = audit416.unit(packet['v'])
    work(name,record,x['cost'][name])
    for stop in STOPS+([] if name=='Static' else LIVE):
        full = stop in STOPS
        layout = build(stop,name)
        eq(np.sort(layout.ravel()),np.arange(stop//384*384))
        tree = layers(keys,layout)
        k = str(stop)+'-'
        path,seen,pair = route(raw,queries if full else queries[:8],layout,tree,stop)
        eq(seen,record[k+'visited'])
        eq(pair,record[k+'final'])
        if full:
            eq(layout,record[k+'order'])
            eq(np.vstack(tree),record[k+'summary'])
            assert record[k+'path'].item()==hashlib.sha256(np.ascontiguousarray(path)).hexdigest()
            use = (y>=0)&(y<stop)
            counts = [use.sum(),(seen[use]==y[use,None]).sum(),(pair[use]==y[use,None]).sum()]
            steps[name][stop] += counts
            observed = path.shape[1]+seen.shape[1]
            assert observed==x['prefix'][name][str(stop)]['dots']==446+128*STOPS.index(stop)
        else:
            eq(path,record[k+'path'])
            assert path.shape[1]+seen.shape[1]<=1597
    eq(record['final'],record['24576-final'])


def read(rows,rule,record,text,name,y):
    rank,feature = audit386.price_inputs(record['observed'],record['reference'])
    score = audit386.apply(feature,rule)
    accept = score>rule['threshold']
    eq(rank,record['rank'])
    near(feature,record['features'])
    near(score,record['score'])
    eq(accept,record['accepted'])
    address = record['final'][np.arange(len(y)),rank]
    eq(address,record['winner'])
    key = name+'-'
    good = rows[key+'won'] = address==y
    rows[key+'reached'] = (record['24576-visited']==y[:,None]).any(1)
    rows[key+'covered'] = (record['final']==y[:,None]).any(1)
    rows[key+'accepted'] = accept
    c = text[key+'full']
    eq(c[good],text['located'][good])
    w = np.where(accept,.75,.0625)[:,None]
    cumulative = -np.logaddexp2(np.log2(w)-np.cumsum(c,axis=1),
                                np.log2(1-w)-np.cumsum(text['recent'],axis=1))
    near(np.diff(cumulative,axis=1,prepend=0),text[key+'mix'])
    rows[name] = (text['recent'].sum(1)-cumulative[:,-1])/32


def pair(out,data,banks):
    paired = arrays(out/'paired.npz')
    found = np.r_[banks[0]['source'],banks[1]['source']]>=0
    ids = np.r_[banks[0]['asked'],banks[1]['asked']]
    for side,matches in enumerate((found,~found)):
        idx = np.flatnonzero(matches)
        order = idx[np.argsort(ids[idx])]
        eq(ids[order],np.flatnonzero(data['eligible']))
        for k in banks[0]:
            near(paired[k][side],np.r_[banks[0][k],banks[1][k]][order])
    return paired


def stats(x,table):
    def recount_group(row,i,take):
        assert row['trials']==take.sum()
        for k,values in table.items():
            if k not in ('asked','source'):
                data = values[i,take]
                near(row[k],data.sum() if data.dtype==bool else data.mean())
    n = len(table['asked'][0])
    assert n==1396
    for i,side in enumerate(('present','missing')):
        recount_group(x['aggregate'][side],i,np.ones(n,bool))
    chapters = table['source'][0]//384
    for lo,hi in zip((0,32,48,56,60),(32,48,56,60,64),strict=True):
        recount_group(x['ages'][f'{lo}-{hi}'],0,(chapters>=lo)&(chapters<hi))
    draws = np.random.default_rng(4511).integers(1396,size=(5000,1396))
    def check(detail,a):
        vals = np.concatenate([a[part].mean(1) for part in np.split(draws,20)])
        near(detail,[a.mean(),*np.quantile(vals,[.025,.975])])
    static = table['Static']
    for name in ARMS[1:]:
        candidate = table[name]
        r = x['effects'][name]
        near(r['retained'],candidate[0].mean()/static[0].mean())
        check(r['delta'],candidate[0]-static[0])
        check(r['relative'],candidate[1]-static[1])
        check(r['present'],candidate[0])
        check(r['missing'],candidate[1])
        check(r['keep90'],candidate[0]-static[0]*.90)
        check(r['keep95'],candidate[0]-static[0]*.95)
        check(r['coverage'],table[name+'-covered'][0].astype(int)-table['Static-covered'][0])
        if name not in ('Log','Align'):
            continue
        cost = x['cost']
        cheap = cost[name]['dots']<=cost['Log']['reset']/4
        if name=='Align':
            cheap &= cost[name]['dots']<=cost['Log']['dots']/2
        assert r['cheap']==cheap
        passes = (r['retained']>=.95 and r['coverage'][0]>=-.02 and
                  min(r['missing'][0],r['relative'][0])>-.001 and cheap)
        sure = (r['keep90'][1]>=0 and r['coverage'][1]>=-.05 and
                min(r['missing'][1],r['relative'][1])>-.001)
        verdict = 'negative' if not passes else 'success' if sure else 'inconclusive'
        assert verdict==r['verdict']==x['decision' if name=='Log' else 'secondary']


def main(out,root):
    x,rule,data,model,old = validate(out,root)
    timings(out/'timings.json',x['timing'])
    both = []
    steps = {k:{n:np.zeros(3,'i8') for n in STOPS} for k in ARMS}
    for b in (0,1):
        raw,q,asked,y = audit443.source(data,96,b)
        packet = arrays(old/f'g96-b{b}-route.npz')
        baseline = arrays(old/f'g96-b{b}-read.npz')
        audit443.rank(packet,raw,q,model)
        stage = arrays(out/f'b{b}-read.npz')
        for key in ('recent','located'):
            eq(stage[key],baseline[key])
        for key in ('full','mix'):
            eq(stage['Static-'+key],baseline['Regroup-'+key])
        build = layouts(audit416.unit(packet['key']))
        table = dict(asked=asked,source=y,recent=stage['recent'].mean(1),located=stage['located'].mean(1))
        for name in ARMS:
            record = arrays(out/f'b{b}-{name}.npz')
            recount(x,name,record,build,packet,y,steps)
            read(table,rule,record,stage,name,y)
            if name=='Static':
                for k in ('score','accepted','rank','observed','reference','final','winner'):
                    eq(record[k],packet['Regroup-'+k])
            print('CPU reproduced bank',b,name,'layouts, work, routes, pricing and predictions',flush=True)
        both.append(table)
    for name,by_size in steps.items():
        for n,counts in by_size.items():
            line = x['prefix'][name][str(n)]
            eq(counts,[line[k] for k in ('examples','reached','covered')])
    stats(x,pair(out,data,both))
    print('Reconstructed arms, controls, rates, costs and verdicts',x['decision'],x['secondary'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
