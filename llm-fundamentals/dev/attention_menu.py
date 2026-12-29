"""F208. Allocate chronological means inside a fixed-cost attention read."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np

import attention_benchmark as b
import attention_credit as old
import attention_replay as a

SPEC = b.HERE.parent/'tasks/00196-attention-menu.json'
F206 = '28bf792ca54807d1bab4a8ff7a10db5ddab7d60a81b99444be5adc96cb473a23'
P = np.array([2,4,8,16,32])
PRIORITIES = ('Long','Short','Key','Blend','Mass')
SHAPES = ('Mild','Tilt','Wide','Sharp')
PROFILES = ('Time8',)+tuple(f'{p}{s}' for p in PRIORITIES for s in SHAPES)
NAMES = ('Time8','Tuned','Static','Shallow','MassTilt','Random','Reverse',
         'ProfileOracle','SwapOracle','UnionOracle')
WINDOWS = old.WINDOWS
ELIGIBLE = dict(Tuned=range(21),Static=range(9),Shallow=(0,9,10,11,12))
MAX_C = 32


def priority(name,widths,scores):
    depth = np.log2(widths).astype(np.int64)-5
    if name=='Long':
        return depth
    if name=='Short':
        return -depth
    return np.floor(scores*4).astype(np.int64)+{'Key':0,'Blend':1,'Mass':3}[name]*depth


def order(values):
    """Stable descending linear bucket scan. At most 65+3*log2(n/32) buckets."""
    digit = values.max()-values
    counts = np.bincount(digit)
    start = counts.cumsum()-counts
    ids = np.empty_like(values)
    for i,key in enumerate(digit):
        ids[start[key]] = i
        start[key] += 1
    return ids


def allocate(name,ids):
    """Return one vote count per rejected parent in canonical route order."""
    c = len(ids)
    parts = np.full(c,8)
    if name=='Time8' or c<16:
        return parts
    high,low,k,rate = {'Mild':(16,4,c//8,2),'Tilt':(16,4,c//4,2),
                       'Wide':(32,4,c//7,6),'Sharp':(32,2,c//5,4)}[name]
    parts[ids[:k]] = high
    parts[ids[-rate*k:]] = low
    return parts


def profile(name,widths,scores,reverse=False):
    if name=='Time8' or len(scores)<16:
        return np.full(len(scores),8)
    j = PROFILES.index(name)-1
    ids = order(priority(PRIORITIES[j//4],widths,scores))
    return allocate(SHAPES[j%4],ids[::-1] if reverse else ids)


def menu(widths,scores):
    options = [np.full(len(widths),8)]
    for name in PRIORITIES:
        ids = order(priority(name,widths,scores))
        options.extend(allocate(s,ids) for s in SHAPES)
    return np.stack(options)


def pick(validation):
    assert validation.shape[-1]==len(PROFILES) and np.isfinite(validation).all()
    totals = validation.reshape(-1,len(PROFILES)).sum(0)
    return {name:int(min(ids,key=totals.__getitem__)) for name,ids in ELIGIBLE.items()}


def route(prefix,q):
    """Same beam as F178. Keep scores already computed on all rejected parents."""
    mem = a.Memory(prefix)
    limit = mem.cut//32
    kept,parents = [],[]
    for depth in reversed(range(limit.bit_length())):
        w = 32<<depth
        count = mem.cut//w
        ids = [j for i in kept for j in (i*2,i*2+1)]
        if count%2:
            ids.append(count-1)
        ids.sort()  # At most nine candidates at any one depth.
        if len(ids)<=4:
            kept = ids
            continue
        scores = mem.keys(np.asarray(ids)*w,w) @ q
        winner = np.argsort(-scores,kind='stable')[:4]
        kept = [ids[i] for i in winner]
        approved = set(kept)
        parents.extend((i*w,w,float(s)/8) for i,s in zip(ids,scores,strict=True) if i not in approved)
    exact = (np.array(kept,dtype=np.int64)[:,None]*32+np.arange(32)).ravel()
    known = np.r_[exact,np.arange(mem.cut,mem.length)]
    x,w,s = np.asarray(parents).reshape(-1,3).T
    assert mem.probe_tokens==0 and np.abs(s).max(initial=0.)<=8.0001
    assert w.sum()+len(known)==prefix.length
    return known,x.astype(int),w.astype(int),s,mem.probes


def contribution(weights,values):
    return np.r_[weights.sum(),weights@values]


def answer(total):
    return total[...,1:]/total[...,:1]


def expand_parent(counts):
    """Owner and within-parent offset for the flattened groups."""
    first = counts.cumsum()-counts
    owner = np.repeat(np.arange(len(counts)),counts)
    offset = np.arange(len(owner))-first[owner]
    return owner,offset


class Reader:
    def __init__(self,prefix,q):
        self.q = np.array(q,np.float64)
        self.tree = prefix
        self.n = prefix.length
        self.known,self.x,self.w,self.s,self.probes = route(prefix,self.q)
        self.c = len(self.s)
        kv = prefix.tree[self.known+prefix.capacity]
        self.exact = np.exp(kv[:,0]@self.q/8)
        self.base = contribution(self.exact,kv[:,1])

    def groups(self,counts,parents,check=False):
        """Access p-1 keys and p values per group of siblings. No full-key read for ranking."""
        if self.tree.length!=self.n:
            raise ValueError('stale read')
        owner,j = expand_parent(counts)
        sizes = self.w[parents]//counts
        assert (sizes*counts==self.w[parents]).all()
        w = sizes[owner]
        x = self.x[parents][owner]+j*w
        ids = self.tree.positions(x,w)
        other = j+1<counts[owner]
        v = np.empty(len(ids))
        v[other] = self.tree.tree[ids[other],0]@self.q/8
        # Residual dot from the parent, exactly one key per parent saved.
        v[~other] = self.s[parents]*counts-np.bincount(owner[other],v[other],minlength=len(counts))
        weights = np.exp(v)*w
        values = self.tree.tree[ids,1]
        if check:
            direct = self.tree.tree[ids,0]@self.q/8
            gap = float(np.max(abs(v-direct),initial=0.))
            assert len(ids)-int(other.sum())==len(counts)
            return gap,contribution(np.exp(direct)*w,values)
        return weights,values,w

    def live(self,parts):
        if parts.shape!=(self.c,) or parts.sum()!=8*self.c or not np.isin(parts,P).all():
            raise ValueError('allocation outside budget')
        weights,values,_ = self.groups(parts,np.arange(self.c))
        return answer(self.base+contribution(weights,values))

    def read(self,name):
        return self.live(profile(name,self.w,self.s))


def bank(r):
    """Offline cache only. Evaluate all five allowed resolutions on each interval."""
    parents = np.repeat(np.arange(r.c),len(P))
    counts = np.tile(P,r.c)
    wt,v,w = r.groups(counts,parents)
    starts = counts.cumsum()-counts
    z = np.add.reduceat(wt,starts)
    moment = np.add.reduceat(wt[:,None]*v,starts,axis=0)
    blocks = np.column_stack((z,moment)).reshape(r.c,len(P),65)
    return blocks,wt,w,starts.reshape(r.c,len(P))


def totals(base,blocks,options):
    indices = np.log2(options).astype(int)-1
    return base+blocks[np.arange(len(blocks)),indices].sum(axis=-2)


@lru_cache(maxsize=16)
def pairs(c):
    return np.triu_indices(c,1)


def swap(base,blocks,target):
    """Exact minimum over uniform and every distinct promotion and donor pair."""
    c = len(blocks)
    plain = blocks[:,2]
    zero = plain.sum(0)+base
    up = zero+blocks[:,3]-plain
    down = blocks[:,1]-plain
    i,j = pairs(c)
    both = down[i]+down[j]
    # Error = ||numerator - target * denominator||^2 / denominator^2.
    # A Gram product keeps the search small and accounts for interactions.
    u = up[:,1:]-up[:,:1]*target
    v = both[:,1:]-both[:,:1]*target
    dist = np.square(u).sum(1)[:,None]+np.square(v).sum(1)+2*(u@v.T)
    dist /= np.square(up[:,:1]+both[:,0])
    dist[i,np.arange(len(i))] = np.inf
    dist[j,np.arange(len(j))] = np.inf
    winner,donors = np.unravel_index(dist.argmin(),dist.shape)
    best = np.square(answer(zero)-target).sum()
    parts = np.full(c,8)
    if dist[winner,donors]<best:
        parts[winner] = 16
        parts[[i[donors],j[donors]]] = 4
        best = float(dist[winner,donors])
    return parts,float(best)


def check_swap():
    rng = np.random.default_rng(208)
    origin = rng.uniform(size=65)
    blocks = rng.uniform(size=(7,5,65))
    target = rng.uniform(size=64)
    part,err = swap(origin,blocks,target)
    cases = [np.full(7,8)]
    for i in range(7):
        for j in range(7):
            for k in range(j+1,7):
                if i in (j,k):
                    continue
                p = np.full(7,8)
                p[i],p[j],p[k] = 16,4,4
                cases.append(p)
    brute = np.square(answer(totals(origin,blocks,np.stack(cases)))-target).sum(1)
    assert len(cases)==106 and np.array_equal(cases[brute.argmin()],part)
    return float(abs(brute.min()-err))


def variation(r,weights,sizes,starts,parts,z):
    """Diagnostic against dense probabilities. The selector never sees these."""
    kv = r.tree.tree[r.tree.capacity:r.tree.capacity+r.n]
    truth = a.dense(r.q,kv)[0]
    old_parent,j = expand_parent(r.w)
    goal = truth[r.x[old_parent]+j]
    result = []
    for levels,normalizer in zip(parts,z,strict=True):
        begin = starts[np.arange(r.c),np.log2(levels).astype(int)-1]
        owner,offset = expand_parent(levels)
        ids = begin[owner]+offset
        split = np.repeat(weights[ids]/sizes[ids],sizes[ids])
        exact = abs(truth[r.known]-r.exact/normalizer).sum()
        result.append(.5*(exact+abs(goal-split/normalizer).sum()))
    return np.array(result)


def bind(source,credit):
    setup = old.bind(source)
    assert b.digest(credit/'verified.json')==F206
    proof = b.load(credit/'verified.json')
    assert proof['setup']==b.digest(credit/'setup.json')
    prior = b.load(credit/'setup.json')
    assert all(prior[k]==v for k,v in setup.items())
    assert b.load(SPEC)['plan_sha256']==b.digest(SPEC.with_suffix('.md'))
    for s in old.SEEDS:
        assert proof['records'][str(s)]['sha']==b.digest(credit/f'{s}.npz')
    setup.update(credit=F206,credit_code=setup['driver'],driver=b.digest(Path(__file__)),
                 spec_sha256=b.digest(SPEC))
    return setup,proof


def controls(z,t,prior):
    def read(raw):
        tree = a.Prefix(len(raw),64)
        tree.extend(raw[:t+1,1:])
        return Reader(tree,raw[t,0])
    r = read(z)
    mem = a.Memory(r.tree)
    exact = a.descent(r.q,mem,4,parts=1)
    assert r.probes==mem.probes
    assert sorted(zip(r.x,r.w))==sorted((x,w) for x,w in exact if w>1)
    assert set(r.known)=={x for x,w in exact if w==1}|set(range(mem.cut,t+1))
    assert r.c>=16 and r.c<=MAX_C
    assert 32*r.c+4*(65+3*int(np.log2(r.w.max()//32)))<=64*r.c
    indices = np.r_[r.known,*[np.arange(x,x+w) for x,w in zip(r.x,r.w,strict=True)]]
    np.testing.assert_array_equal(np.sort(indices),np.arange(t+1))
    options = menu(r.w,r.s)
    assert np.all(options.sum(1)==8*r.c) and (options<=r.w).all()
    readouts = np.stack([r.read(name) for name in PROFILES])
    direct,errors = [],[]
    for parts in options:
        gap,total = r.groups(parts,np.arange(r.c),check=True)
        direct.append(answer(r.base+total))
        errors.append(gap)
    fixed = np.max(abs(readouts[0]-prior))
    shared = answer(totals(r.base,bank(r)[0],options))
    changed = z.copy()
    changed[t+1:] = np.nan
    r2 = read(changed)
    return (float(fixed),max(errors),float(max(abs(readouts-direct).max(),abs(readouts-shared).max())),
            float(abs(readouts-np.stack([r2.read(name) for name in PROFILES])).max()))


def preflight(folder,credit):
    oracle = check_swap()
    metrics = []
    for seed in old.SEEDS:
        with np.load(credit/f'{seed}.npz') as data:
            originals = data['answers'][:,:,:,1]
        for h in range(16):
            l,k = divmod(h,4)
            z,_ = a.load_head(folder,f'report-{seed}',l+1,k+1)
            for j,start in enumerate(WINDOWS):
                metrics.append(controls(z,start+61,originals[h,j,61]))
    fixed,residual,direct,edit = np.max(metrics,axis=0)
    checks = {('errors','inputs'):(0,4),('max','future'):(edit,len(metrics)),
              ('errors','cost'):(0,len(PROFILES)),('max','oracle'):(oracle,1),
              ('max','time8'):(fixed,len(metrics)),('max','residual'):(residual,len(metrics)),
              ('max','answer'):(direct,len(metrics))}
    assert max(x for x,_ in checks.values())<=1e-10
    spec = b.load(SPEC)
    print('admission',checks,flush=True)
    return [dict(metric=row['metric'],group=row['group'],value=float(v),count=n)
            for row in spec['input']+spec['control']+spec['measurement']
            for v,n in [checks[row['metric'],row['group']]]]


def readers(z):
    tree = a.Prefix(len(z),64)
    for j,start in enumerate(WINDOWS):
        for i in range(128):
            t = start+i
            tree.extend(z[tree.length:t+1,1:])
            yield j,i,Reader(tree,z[t,0])


def fit(z):
    losses = np.empty((4,128,len(PROFILES)))
    for j,i,r in readers(z):
        options = menu(r.w,r.s)
        estimates = answer(totals(r.base,bank(r)[0],options))
        kv = r.tree.tree[r.tree.capacity:r.tree.capacity+r.n]
        target = a.dense(r.q,kv)[1]
        losses[j,i] = np.square(estimates-target).sum(1)
    return losses,pick(losses)


def autonomous(r,options,selected,seed):
    # Every policy here is chosen before any report answer is inspected.
    allocated = [options[0],*[options[selected[k]] for k in ELIGIBLE],
                 options[PROFILES.index('MassTilt')]]
    allocated.append(np.random.default_rng(seed).permutation(allocated[1]))
    allocated.append(profile(PROFILES[selected['Tuned']],r.w,r.s,reverse=True))
    return allocated


def job(args):
    folder,seed,h = args
    l,k = divmod(h,4)
    valid,_ = a.load_head(folder,f'validation-{seed}',l+1,k+1)
    calibration,selected = fit(valid)
    z,_ = a.load_head(folder,f'report-{seed}',l+1,k+1)
    shape = (4,128,len(NAMES))
    answers = np.empty((*shape,64))
    tv = np.empty(shape)
    choices = np.zeros((*shape,MAX_C),np.uint8)
    profile_error = np.empty((4,128,len(PROFILES)))
    widths = np.zeros((4,128,MAX_C),np.int32)
    parent = np.zeros_like(widths,dtype=float)
    layout = np.empty((4,128,4),np.int32)
    for j,i,r in readers(z):
        options = menu(r.w,r.s)
        live = autonomous(r,options,selected,[208,seed,h,j,i])
        # Complete all live choices before the shared evaluator reads the target.
        blocks,weights,sizes,starts = bank(r)
        predictions = answer(totals(r.base,blocks,options))
        kv = r.tree.tree[r.tree.capacity:r.tree.capacity+r.n]
        target = a.dense(r.q,kv)[1]
        err = np.square(predictions-target).sum(1)
        profile_error[j,i] = err
        winner = options[err.argmin()]
        triple,best = swap(r.base,blocks,target)
        union = winner if err.min()<=best else triple
        levels = np.stack([*live,winner,triple,union])
        assert np.all(levels.sum(1)==8*r.c)
        all_totals = totals(r.base,blocks,levels)
        out = answer(all_totals)
        assert abs(np.square(out[-2]-target).sum()-best)<1e-10
        assert abs(np.square(out[-1]-target).sum()-min(best,err.min()))<1e-10
        answers[j,i] = out
        tv[j,i] = variation(r,weights,sizes,starts,levels,all_totals[:,0])
        choices[j,i,:,:r.c] = levels
        widths[j,i,:r.c] = r.w
        parent[j,i,:r.c] = r.s
        layout[j,i] = [r.c,int(r.w.sum()),r.probes,len(r.known)]
        # Execute one real adaptive branch without the offline candidate bank.
        actual = r.read(PROFILES[selected['Tuned']])
        assert abs(actual-out[1]).max()<=1e-10
    return dict(validation=calibration,profiles=profile_error,answers=answers,tv=tv,
                widths=widths,scores=parent,layout=layout,choices=choices)


def summarize(data,previous,reference):
    targets = previous['targets']
    prior = previous['answers']
    np.testing.assert_array_equal(data['layout'],previous['layout'])
    np.testing.assert_allclose(data['answers'][...,0,:],prior[...,1,:],atol=1e-10,rtol=0)
    np.testing.assert_allclose(data['tv'][...,0],previous['tv'][...,1],atol=1e-10,rtol=0)
    baseline = np.square(targets-prior[...,0,:]).sum(-1)
    tail = np.argsort(np.argsort(-baseline,axis=-1,kind='stable'),axis=-1)<13
    assert tail.sum()==832
    norm = np.square(targets).sum(-1)
    err = np.square(data['answers']-targets[...,None,:]).sum(-1)
    c,d,probes,exact = np.moveaxis(data['layout'],-1,0)
    counts = data['choices'].sum(-1,dtype=np.int64)
    assert np.all(counts==8*c[...,None])
    assert np.all(c>=16) and np.all(d==data['widths'].sum(-1))
    fixed = probes+2*exact+16*c
    actual = probes[...,None]+2*exact[...,None]+(counts-c[...,None])+counts+c[...,None]
    assert np.all(actual==fixed[...,None])
    assert int(fixed.sum())==reference['results']['Time8']['total']
    applied = [pick(v) for v in data['validation']]
    fitted = {name:[PROFILES[a[name]] for a in applied] for name in ELIGIBLE}
    buckets = 65+3*np.log2(data['widths'].max(-1)//32).astype(int)
    scalar = 32*c+4*buckets
    assert np.all(scalar<=64*c)
    work = dict(charged=int(fixed.sum()),vector_only=int((fixed-c).sum()),
                gate_scalar_bound=int(scalar.sum()),gate_scalar_cap=int(64*c.sum()),
                route=int(probes.sum()),exact=int(exact.sum()),parents=int(c.sum()),
                summary_keys=int(7*c.sum()),summary_values=int(8*c.sum()),peak=int(fixed.max()),
                gate=int(c.sum()),swap_triples=int((c*(c-1)*(c-2)//2).sum()),
                offline_bank_keys=int(57*c.sum()),offline_bank_values=int(62*c.sum()))
    table = {}
    for ix,name in enumerate(NAMES):
        e = err[...,ix]
        rms = lambda part:float(np.sqrt(e[part].sum()/norm[part].sum()))
        count = data['choices'][...,ix,:]
        table[name] = dict(rms=rms(...),tail=rms(tail),ordinary=rms(~tail),
                           p95=float(np.percentile(np.sqrt(e/norm),95)),
                           tv=float(data['tv'][...,ix].mean()),
                           uniform=int(((count==8)|(count==0)).all(-1).sum()),
                           histogram=[int((count==v).sum()) for v in P])
    fixed,main,rand,static,shallow = [table[k] for k in ('Time8','Tuned','Random','Static','Shallow')]
    assert abs(fixed['rms']-reference['results']['Time8']['rms'])<1e-10
    checks = dict(matched=True,overall=main['rms']<=.98*fixed['rms'],random=main['rms']<=.98*rand['rms'],
                  tail=main['tail']<=.98*fixed['tail'],ordinary=main['ordinary']<=1.01*fixed['ordinary'])
    extra = main['rms']<=.99*min(static['rms'],shallow['rms'])
    return dict(results=table,checks=checks,passed=all(checks.values()),priority_gain=extra,
                work=work,fitted=fitted)


def main(mode,out,source,credit,workers):
    start = time.monotonic()
    info,prior = bind(source,credit)
    folder = source/'pack'
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        b.write(gate,dict(info,observations=preflight(folder,credit)))
        return
    verify = mode=='verify'
    assert mode in ('run','verify') and all(b.load(gate)[k]==v for k,v in info.items())
    records = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed in old.SEEDS:
            rows = list(pool.map(job,[(folder,seed,h) for h in range(16)]))
            data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
            assert all(np.isfinite(v).all() for v in data.values())
            path = out/f'{seed}.npz'
            if not verify:
                np.savez(path,**data)
            with np.load(path) as stored:
                assert set(data)==set(stored.files)
                for k,v in data.items():
                    np.testing.assert_array_equal(stored[k],v)
            with np.load(credit/f'{seed}.npz') as old_data:
                result = summarize(data,old_data,prior['records'][str(seed)])
            records[str(seed)] = dict(result,sha=b.digest(path))
            print(seed,result['checks'],result['priority_gain'],round(time.monotonic()-start,2),'s',flush=True)
            for name,row in result['results'].items():
                print(name,*[round(row[k],6) for k in ('rms','tail','ordinary','tv','p95','uniform')],flush=True)
    passes = sum(r['passed'] for r in records.values())
    obj = dict(setup=b.digest(gate),records=records,decision=['negative','inconclusive','success'][passes],
               priority_gain=all(r['priority_gain'] for r in records.values()),names=list(NAMES),
               profiles=list(PROFILES))
    if verify:
        assert obj==b.load(out/'scores.json')
    b.write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],round(time.monotonic()-start,2),'s',flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:5]),int(sys.argv[5]))
