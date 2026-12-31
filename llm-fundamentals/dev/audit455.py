"""F455. Independent reconstruction of the append schedule, quotas and paired outcomes."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np

import audit416
import audit443
import audit451
from audit257 import digest,load
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00443-subword-runfair.json'
PIN = '3132aff5e798c92ac00b101ac8552912581b1773319558b4cb6c6822b14c4539'
STOPS = (21504,24576)
BASE = ('Log','Chunks','Align','Catch','Pages')
OWNER = {k:k for k in BASE}|{'Fair':'Log','FairAlign':'Align'}
LIVE = (2,383,767,768,1153,6143,6144,6145,12288,12289,21505,24575)
eq = np.testing.assert_array_equal
near = audit451.near


def validate(out,root):
    src = root/'exp_00451/001_runs'
    ref,rule,data,model,fixed = audit451.validate(src,root)
    assert digest(src/'verified.json')==PIN
    x,base,cfg = load(out/'verified.json'),load(src/'setup.json'),load(out/'setup.json')
    assert x==load(out/'scores.json') and x['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert cfg['f451']==PIN and x['timing_sha']==digest(out/'timings.json')
    for k in ('pilot','device','rule','frozen'):
        assert cfg[k]==base[k]
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    assert len(x['raw'])==2*(5+2*(5+7+1))+2
    for tag,h in x['raw'].items():
        assert digest(out/(tag+'.npz'))==h
    return x,src,ref,rule,data,model,fixed


def front(name,wave):
    if name not in ('Pages','Catch'):
        return audit451.blocks(wave)
    widths = [384<<k for k in range(6,-1,-1) if wave&(1<<k)]
    if name=='Catch' and len(widths)==1 and wave>1:
        widths = [wave*192]*2
    return widths


def starts(widths):
    return [(sum(widths[:i]),m) for i,m in enumerate(widths)]


def pipeline(name,trace,previous,known):
    if name not in ('Pages','Catch'):
        audit451.work(name,trace,known)
        eq(trace['ledger'],previous['ledger'])
        for i in range(1,65):
            eq(trace[f'wave{i}'],previous[f'wave{i}'])
        return
    def counts(n):
        return np.array([n//m - int(name=='Catch' and n==m) for m in (2,4,8,16,32,64)])
    totals = []
    for n in range(1,65):
        widths = front(name,n)
        eq(trace[f'wave{n}'],starts(widths))
        merges = counts(n)-counts(n-1)
        assert set(merges.tolist())<={0,1}
        rewrites = [384]
        for k in np.flatnonzero(merges):
            if name=='Catch' or k==3:
                rewrites.append(768<<int(k))
        missing = sum((n+(1<<k)-1)>>k for k in range(1,(n-1).bit_length()+1))
        inner = sum(w//384-1 for w in widths)
        links = missing-inner+int(merges.sum())-len(rewrites)+1
        slots = sum(m*((m//3).bit_length()-1) for m in rewrites)
        reset = 7*sum(m*((m//3).bit_length()-1) for m in widths)
        totals.append([len(rewrites),int(merges.sum()),sum(rewrites),sum(m//3-1 for m in rewrites),
                       slots,slots*7,0,sum(2*m//3-1 for m in rewrites),links,reset,max(rewrites)])
    eq(trace['ledger'],totals)


def operations(x,ledger,stop,reset):
    records = ledger[:stop//384]
    for i,k in enumerate(('published','rebuilt','remapped','splits','split_rows','projected',
                          'align','summaries','bridge')):
        assert x[k]==records[:,i].sum()
    dots = records[:,5]+records[:,6]
    assert x['dots']==dots.sum() and x['worst']==dots.max()
    assert x['sort_elements']==6*x['split_rows'] and x['sort_groups']==6*x['splits']
    assert x['largest']==records[:,-1].max() and x['max_remap']==records[:,2].max()
    assert x['reference']==reset[:len(records),9].sum()


def layout_function(keys):
    build = audit451.layouts(keys)
    @lru_cache(None)
    def grouped(first,m):
        return first+audit451.layouts(keys[first:first+m])(m,'Static')
    def layout(stop,kind):
        n = stop//384*384
        if not n:
            return np.empty((0,3),dtype=int)
        if kind=='Catch':
            return np.vstack([grouped(i,m) for i,m in starts(front(kind,n//384))])
        if kind=='Pages':
            cut = n//6144*6144
            return np.vstack([grouped(i,6144) for i in range(0,cut,6144)]
                              +[grouped(i,384) for i in range(cut,n,384)])
        return build(n,kind)
    return layout


def reserved(raw,q,layout,levels,rules):
    """Assign each ranked child an owner and consume that owner's quota serially."""
    active = np.ones((len(q),1),'<i4')
    path = []
    ends = rules[:,1]
    for i,layer in enumerate(levels,1):
        start = 1<<i
        ids = np.repeat(active*2,2,axis=1)
        ids[:,1::2] += 1
        local = ids-start
        valid = local<len(layer)
        ids[~valid] = -1
        path.append(ids)
        local[~valid] = 0
        sims = []
        for j in range(0,len(q),32):
            row = slice(j,j+32)
            sims.append((q[row,None]*layer[local[row]]).sum(-1))
        score = np.vstack(sims)
        score[~valid] = -np.inf
        ranked = np.take_along_axis(ids,np.argsort(-score,kind='stable'),axis=1)
        width = min(64,len(layer))
        if ranked.shape[1]<=width:
            active = ranked
            continue
        chunk = 3<<(len(levels)-i)
        lo = (ranked-start)*chunk
        owner = np.searchsorted(ends,lo,side='right')
        active = np.empty((len(q),width),'<i4')
        for r in range(len(q)):
            available = rules[:,2].tolist()
            claimed,spare = [],[]
            for col,k in enumerate(owner[r].tolist()):
                a = lo[r,col]
                if (k<len(available) and available[k] and a>=rules[k,0]
                        and a+chunk<=rules[k,1]):
                    available[k] -= 1
                    claimed.append(col)
                else:
                    spare.append(col)
            kept = sorted(claimed+spare[:width-len(claimed)])
            active[r] = ranked[r,kept]
        assert active.min()>=start
    selected = layout[active-(1<<len(levels))].reshape(len(q),-1)
    final = []
    for s in range(0,len(q),32):
        r = slice(s,s+32)
        ids = np.sort(selected[r])
        score = (q[r,None]*raw[ids]).sum(-1)
        final.append(np.take_along_axis(ids,np.argsort(-score,kind='stable')[:,:2],axis=1))
    return np.hstack(path),selected,np.vstack(final)


def audit_search(arm,route,state,order,layers,q,raw,stop):
    widths = front(OWNER[arm],stop//384)
    eq(starts(widths),state['frontier'])
    if arm in ('Fair','FairAlign'):
        rules = np.array([(i,i+m,m*64//stop) for i,m in starts(widths)])
        eq(rules,route['rules'])
        path,opened,chosen = reserved(raw,q,order,layers,rules)
        for a,b,quota in rules:
            assert (((opened>=a)&(opened<b)).sum(1)>=quota*3).all()
    else:
        assert route['rules'].shape==(0,3)
        path,opened,chosen = audit451.route(raw,q,order,layers,stop)
    assert opened.shape==(1396,192) and opened.min()>=0 and opened.max()<stop
    assert path.shape==(1396,992 if stop==21504 else 1022)
    assert route['path'].item()==hashlib.sha256(np.ascontiguousarray(path)).hexdigest()
    eq(opened,route['visited'])
    eq(chosen,route['final'])


def bank(out,x,src,ref,rule,data,model,fixed,b):
    text,words,ask,y = audit443.source(data,96,b)
    packet = arrays(fixed/f'g96-b{b}-route.npz')
    audit443.rank(packet,text,words,model)
    raw,q = packet['key'],audit416.unit(packet['v'])
    keys = audit416.unit(raw)
    layout = layout_function(keys)
    gold = arrays(src/f'b{b}-read.npz')
    output = {}
    for stop in STOPS:
        output[stop] = dict(asked=ask,source=y,recent=gold['recent'].mean(1),
                            located=gold['located'].mean(1))
    reset = arrays(src/f'b{b}-Log.npz')['ledger']
    for name in BASE:
        old = arrays(src/f'b{b}-{name}.npz') if name in ('Log','Align','Chunks') else None
        trace = arrays(out/f'b{b}-{name}.npz')
        pipeline(name,trace,old,ref['cost'].get(name))
        if old is None:
            for stop in LIVE:
                order = layout(stop,name)
                views = audit451.route(raw,q[:8],order,audit451.layers(keys,order),stop)
                for k,arr in zip(('path','visits','final'),views,strict=True):
                    eq(arr,trace[f'live{stop}-{k}'])
        for stop in STOPS:
            label = f'b{b}-{stop}-'
            operations(x[str(stop)]['work'][name],trace['ledger'],stop,reset)
            state = arrays(out/(label+name+'-index.npz'))
            order = layout(stop,name)
            means = audit451.layers(keys,order)
            eq(order,state['order'])
            eq(np.vstack(means),state['summary'])
            costs = arrays(out/(label+'read.npz'))
            for k in ('recent','located'):
                eq(costs[k],gold[k])
            for arm,owner in OWNER.items():
                if owner!=name:
                    continue
                a = arrays(out/(label+arm+'.npz'))
                audit_search(arm,a,state,order,means,q,raw,stop)
                if arm==name and old is not None and stop==24576:
                    for k in ('score','accepted','winner','final','observed','reference'):
                        eq(a[k],old[k])
                    for k in ('full','mix'):
                        eq(costs[arm+'-'+k],gold[arm+'-'+k])
                a['24576-visited'] = a['visited']
                audit451.read(output[stop],rule,a,costs,arm,y)
                output[stop][arm+'-slots'] = (a['visited']>=stop-1536).sum(1)
        print('CPU verified both checkpoints for bank',b,name,flush=True)
    state = arrays(src/f'b{b}-Static.npz')
    audit451.read(output[24576],rule,state,gold,'Static',y)
    output[24576]['Static-slots'] = (state['24576-visited']>=23040).sum(1)
    return output


def compare_pairs(out,x,banks,n):
    t = arrays(out/f'paired{n}.npz')
    all_rows = {k:np.r_[banks[0][n][k],banks[1][n][k]] for k in banks[0][n]}
    y = all_rows['source']
    eligible = np.sort(all_rows['asked'][(y>=0)&(y<n)])
    count = len(eligible)
    assert count==(1211 if n==21504 else 1396)
    for side,test in enumerate((y>=0,y<0)):
        rows = np.flatnonzero(test&np.isin(all_rows['asked'],eligible))
        ix = rows[np.argsort(all_rows['asked'][rows])]
        eq(all_rows['asked'][ix],eligible)
        for k,a in all_rows.items():
            near(a[ix],t[k][side])
    report = x[str(n)]
    base = 'Log' if n==21504 else 'Static'
    assert report['comparison']==base
    assert report['positions']==1302 and report['dots']==(1184 if n==21504 else 1214)
    seed = 4552 if n==21504 else 4551
    draw = np.random.default_rng(seed).integers(count,size=(5000,count))
    def ci(record,array):
        scores = np.concatenate([array[i].mean(1) for i in np.split(draw,20)])
        near(record,[array.mean(),*np.quantile(scores,[.025,.975])])
    for name,summary in report['effects'].items():
        v = t[name]
        for side,k in enumerate(('present','missing')):
            ci(summary[k],v[side])
        ci(summary['delta'],v[0]-t[base][0])
        ci(summary['relative'],v[1]-t[base][1])
        ci(summary['overLog'],v[0]-t['Log'][0])
        ci(summary['coverage'],t[name+'-covered'][0].astype(int)-t[base+'-covered'][0])
        near(summary['retained'],v[0].mean()/t[base][0].mean())
        slots = t[name+'-slots']
        near(summary['exposure'],slots.mean())
        assert summary['empty']==(slots==0).sum()
        recent = t['source'][0]>=n-1536
        for label,use in (('all',np.ones(count,bool)),('old',~recent),('new',recent)):
            r = summary[label]
            assert r['n']==use.sum()
            near(r['present'],v[0,use].mean())
            near(r['missing'],v[1,use].mean())
            assert r['reached']==t[name+'-reached'][0,use].sum()
            for field,total,pos,neg in (('covered','covered','gained','lost'),('won','winner','won','gave')):
                a = t[name+'-'+field][0,use].astype(int)
                d = a-t['Log-'+field][0,use]
                assert r[total]==a.sum() and r[pos]==(d>0).sum() and r[neg]==(d<0).sum()
        if n==21504 or name not in ('Fair','FairAlign','Catch','Pages'):
            continue
        ci(summary['keep95'],v[0]-.95*t[base][0])
        ci(summary['keep90'],v[0]-.90*t[base][0])
        cost = report['work'][OWNER[name]]
        cheap = cost['dots']<=cost['reference']/4
        assert summary['cheap']==cheap
        point = (summary['retained']>=.95 and summary['coverage'][0]>=-.02 and
                 min(summary['missing'][0],summary['relative'][0])>-.001 and cheap)
        interval = (summary['keep90'][1]>=0 and summary['coverage'][1]>=-.05 and
                    min(summary['missing'][1],summary['relative'][1])>-.001)
        state = 'negative' if not point else 'success' if interval else 'inconclusive'
        assert summary['verdict']==x['decisions'][name]==state


def timings(out,x):
    series = load(out/'timings.json')
    assert len(series)==2 and all(len(r)==3 for r in series)
    def triple(x):
        s = sorted(x)
        assert len(s)==6 and s[0]>0
        return s[0],(s[2]+s[3])/2,s[-1]
    for arm,owner in OWNER.items():
        samples = [r[owner] for b in series for r in b]
        times = np.array([r['times'] for r in samples])
        assert times.shape==(6,64) and times.min()>0
        row = x['timing'][arm]
        near(row['build'],triple(times.sum(1)+[r['initial'] for r in samples]))
        near(row['worst'],triple(times.max(1)))
        near(row['typical'],triple(np.median(times,axis=1)))
        for n in ('21504','24576'):
            near(row['search'][n],triple(r['queries'][n][arm] for r in samples))


def main(out,root):
    x,src,ref,rule,data,model,fixed = validate(out,root)
    timings(out,x)
    both = [bank(out,x,src,ref,rule,data,model,fixed,b) for b in (0,1)]
    for n in STOPS:
        compare_pairs(out,x,both,n)
    print('CPU verified work, selections, prices, mixtures and decisions',x['decisions'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
