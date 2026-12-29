"""F206. Causal spending across questions. Standalone FP64 NumPy attention."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

import attention_replay as a
import attention_sharing as sharing
import attention_benchmark as b

SPEC = b.HERE.parent/'tasks/00194-attention-credit.json'
F178 = 'e4113ec9ba593d8b958f4690de725db1e075aac372468706a38af30aef010a35'
SEEDS = (1461,1462)
WINDOWS = sharing.SPANS
T = 128
LEVELS = (4,8,16,0)  # zero means a complete query
LIVE = ('Disagree','Mass','Reverse','Periodic','Random','Exact','ExactRandom')
NAMES = ('Cheap','Time8','Fine',*LIVE,'Oracle','ExactOracle')
QUANTILES = (.25,1/3,.5,2/3,.75)


class Reader:
    """One decision at the current prefix. No reference answer or future query."""
    def __init__(self,prefix,q):
        q = np.asarray(q,np.float64)
        assert q.shape==(64,)
        self.tree = prefix
        self.n = prefix.length
        memory = a.Memory(prefix)
        # Same 4-leaf beam as F178, saving rejected parents before subdivision.
        route = np.asarray(a.descent(q,memory,4,parts=1),np.int64).reshape(-1,2)
        exact = route[:,1]==1
        self.x,self.w = route[~exact].T
        self.c,self.d = len(self.x),int(self.w.sum())
        self.probes = memory.probes
        self.known = np.r_[route[exact,0],np.arange(memory.cut,self.n)]
        assert len(self.known)+self.d==self.n and memory.probe_tokens==0
        self.q = q/8
        self.votes = self._weights(self.known,np.ones_like(self.known))
        self.exact_sum = self.votes.sum()
        self.coarse = None

    def _weights(self,x,w):
        """Read keys only. F178's normalized logit magnitudes are at most eight."""
        k = self.tree.tree[self.tree.positions(x,w),0]
        weights = np.exp(k @ self.q)*w
        assert np.isfinite(weights).all()
        return weights

    def _groups(self,parts):
        if parts:
            size = self.w//parts
            assert np.array_equal(size*parts,self.w)
            x = (self.x[:,None]+size[:,None]*np.arange(parts)).ravel()
            w = np.repeat(size,parts)
        else:
            # A complete read keeps all previously scored exact keys. Fetch only
            # the positions that were in the rejected intervals.
            x = np.concatenate([np.arange(i,i+n) for i,n in zip(self.x,self.w,strict=True)]
                               or [np.zeros(0,dtype=np.int64)])
            w = np.ones_like(x)
        return x,w,self._weights(x,w)

    def gate(self):
        if self.tree.length!=self.n:
            raise ValueError('prefix changed during read')
        if self.coarse is None:
            self.coarse = self._groups(4)
        raw = self.coarse[2]
        remote = raw.sum()
        z = remote+self.exact_sum
        disagree = abs(raw[0::2]-raw[1::2]).sum()/z
        return float(disagree),float(remote/z)

    def answer(self,parts):
        if self.tree.length!=self.n or parts not in LEVELS:
            raise ValueError('stale query or unknown budget')
        x,w,e = self.coarse if parts==4 and self.coarse is not None else self._groups(parts)
        pos = np.r_[self.known,x]
        sizes = np.r_[np.ones_like(self.known),w]
        prob = np.r_[self.votes,e]
        prob /= self.exact_sum+e.sum()
        values = self.tree.tree[self.tree.positions(pos,sizes),1]
        return prob @ values,pos,sizes,prob

    def layout(self):
        return self.c,self.d,self.probes,len(self.known)


def schedule(c,d,dense=False):
    """Operating windows (first included, last exclusive, high resolution)."""
    if c<=0:
        return []
    if dense:
        # Save 7C per arrival, including the arrival on which we spend.
        first = (2*d-4*c-1)//(7*c)
        start = max(0,(first+3)//4*4)
        if start+4<=T:
            return [(i,i+4,0 if i==start else 16) for i in range(start,T,4)]
    return [(i,min(i+4,T),16) for i in range(3,T,4)]


def charge(parts,c,d):
    """Cost beyond shared route and exact reads. Includes a one-unit decision."""
    return 5*c+(2*d if parts==0 else (4*c if parts==4 else 32*c))


def thresholds(values):
    assert values.ndim==2 and values.shape[1]==2 and np.isfinite(values).all()
    return np.quantile(values,QUANTILES,axis=0)


class Wallet:
    """One head. Account for a known-size incoming block with unchanged geometry."""
    def __init__(self,method,c,d,limits,seed):
        if method not in LIVE:
            raise ValueError('unknown live policy')
        self.method,self.c,self.d = method,int(c),int(d)
        self.i,self.balance = 0,0
        self.limits = limits
        self.windows = iter(schedule(c,d,method.startswith('Exact')))
        self.next = next(self.windows,None)
        self.rng = np.random.default_rng(seed)

    def choose(self,signal):
        if self.i>=T:
            raise ValueError('block complete')
        i,m = self.i,self.method
        choice = 4
        if self.next and i>=self.next[0]:
            first,end,resolution = self.next
            left = end-i
            assert 1<=left<=4
            if m.endswith('Random'):
                if i==first:
                    self.pick = int(self.rng.integers(first,end))
                activate = i==self.pick
            elif m=='Periodic':
                activate = i==first
            elif m=='Reverse':
                activate = left==1 or signal[0]<=self.limits[4-left,0]
            else:
                j = int(m=='Mass')
                activate = left==1 or signal[j]>=self.limits[left,j]
            if activate:
                choice = resolution
                self.next = next(self.windows,None)
        self.balance += 16*self.c-charge(choice,self.c,self.d)
        assert self.balance>=0
        self.i += 1
        return choice


def spend(prefix,q,wallet):
    """Run just the chosen branch. Suitable for a causal prefix outside the audit."""
    reader = Reader(prefix,q)
    assert (reader.c,reader.d)==(wallet.c,wallet.d)
    choice = wallet.choose(reader.gate())
    return reader.answer(choice),choice,wallet.balance


def bind(old):
    if not __debug__:
        raise RuntimeError('Assertions required')
    info = sharing.bind(old)
    assert info['prior']==F178 and b.digest(SPEC.with_suffix('.md'))==b.load(SPEC)['plan_sha256']
    assert tuple(WINDOWS)==(4096,5376,6656,8064)
    info.update(spec_sha256=b.digest(SPEC),driver=b.digest(Path(__file__)))
    return info


def controlled(z,t):
    """Check the compact Time8 and full paths against independent originals."""
    def run(source):
        pre = a.Prefix(len(source),64)
        pre.extend(source[:t+1,1:])
        q = source[t,0].astype(float)
        reader = Reader(pre,q)
        signals = reader.gate()
        original = a.Memory(pre)
        cells = a.descent(q,original,4,parts=8)
        y = a.attend(q,original,cells,4)[0]
        assert reader.probes==original.probes
        fixed = np.max(abs(reader.answer(8)[0]-y))
        full = a.dense(q,source[:t+1,1:].astype(float))[1]
        complete = np.max(abs(reader.answer(0)[0]-full))
        return fixed,complete,np.concatenate([signals,*[reader.answer(v)[0] for v in LEVELS]])
    fixed,complete,x = run(z)
    changed = z.copy()
    changed[t+1:] = np.nan
    return fixed,complete,float(abs(run(changed)[2]-x).max())


def fixtures():
    z = np.random.default_rng(206).normal(size=(4096,3,64))
    z[:,1] = 0
    z[-1,0] = 1
    def run(data):
        pre = a.Prefix(len(data),64)
        pre.extend(data[:,1:])
        r = Reader(pre,data[-1,0])
        r.gate()
        y = a.dense(data[-1,0],data[:,1:])[1]
        return r,[np.linalg.norm(r.answer(k)[0]-y) for k in LEVELS]
    reader,uniform = run(z)
    # A spike and an opposite key in the same fine group keep every route mean fixed.
    j = int(reader.x[np.argmax(reader.w)])
    z[j,1] = 2
    z[j+1,1] = -2
    z[j,2] = 10
    _,spike = run(z)
    assert spike[3]<1e-10 and max(uniform)<1e-10 and spike[0]>.1
    limits = thresholds(np.random.default_rng(206).random((128,2)))
    for name in LIVE:
        w = Wallet(name,25,7808,limits,206)
        picks = [w.choose((i%2,.5)) for i in range(128)]
        if name.startswith('Exact'):
            assert picks.count(0)==1
        else:
            assert picks.count(16)==32 and w.balance==0
    return float(max(uniform)),float(spike[0])


def preflight(folder):
    uniform,spike = fixtures()
    records = []
    for case in b.CASES:
        native = sharing.native(folder,case)
        for layer,head in np.ndindex(4,4):
            z,_ = a.load_head(folder,case,layer+1,head+1)
            for start in WINDOWS:
                records.append((native,*controlled(z,start+61)))
        print('native',case,native,flush=True)
    native,original,full,edit = np.asarray(records).max(0)
    assert native<=1e-4 and max(original,full,edit)<=1e-10
    checks = {('errors','identity'):(0,4),('max','future'):(edit,len(records)),
              ('max','uniform'):(uniform,4),('min','spike'):(spike,1),
              ('errors','bank'):(0,T),('max','native'):(native,len(records)*T),
              ('max','time8'):(original,len(records)),('max','full'):(full,len(records))}
    limits = b.load(SPEC)
    print('admission',checks,flush=True)
    return [dict(metric=r['metric'],group=r['group'],value=float(v),count=n)
            for r in limits['input']+limits['control']+limits['measurement']
            for v,n in [checks[r['metric'],r['group']]]]


def readers(z):
    pre = a.Prefix(len(z),64)
    for window,start in enumerate(WINDOWS):
        for i in range(T):
            t = start+i
            pre.extend(z[pre.length:t+1,1:])
            yield window,i,Reader(pre,z[t,0])


def oracle(level_error,c,d,dense):
    """Retrospective only. Choose one position per eligible spending window."""
    choices = np.full(T,4)
    for start,end,resolution in schedule(c,d,dense):
        sub = level_error[start:end]
        ix = np.argmax(sub[:,0]-sub[:,LEVELS.index(resolution)])
        choices[start+ix] = resolution
    return choices


def job(args):
    folder,seed,layer,head = args
    valid,_ = a.load_head(folder,f'validation-{seed}',layer+1,head+1)
    validation = np.array([r.gate() for _,_,r in readers(valid)])
    limits = thresholds(validation)
    z,_ = a.load_head(folder,f'report-{seed}',layer+1,head+1)
    shape = (len(WINDOWS),T)
    signals = np.empty((*shape,2))
    layouts = np.empty((*shape,4),np.int64)
    answers = np.empty((*shape,len(LEVELS),64))
    targets = np.empty((*shape,64))
    tv = np.empty((*shape,len(LEVELS)))
    choices = np.empty((*shape,len(NAMES)),np.int16)
    choices[:,:,:3] = [4,8,16]
    for j,i,r in readers(z):
        if i==0:
            wallets = {method:Wallet(method,r.c,r.d,limits,[206,seed,layer,head,j])
                       for method in LIVE}
        layouts[j,i] = r.layout()
        signals[j,i] = r.gate()
        for method,w in wallets.items():
            assert (w.c,w.d)==(r.c,r.d)
            choices[j,i,NAMES.index(method)] = w.choose(signals[j,i])
        # All causal decisions are fixed. Evaluate alternatives for the controls and audit.
        results = [r.answer(k) for k in LEVELS]
        q = z[r.n-1,0].astype(float)
        weights,y = a.dense(q,r.tree.tree[r.tree.capacity:r.tree.capacity+r.n])
        targets[j,i] = y
        for k,(answer,x,size,p) in enumerate(results):
            answers[j,i,k] = answer
            tv[j,i,k] = .5*abs(a.expand(r.n,x,size,p)-weights).sum()
        if i==T-1:
            err = np.square(answers[j]-targets[j,:,None]).sum(-1)
            choices[j,:,-2] = oracle(err,r.c,r.d,False)
            choices[j,:,-1] = oracle(err,r.c,r.d,True)
    assert np.max(tv[:,:,-1])<1e-10 and np.max(abs(targets-answers[:,:,-1]))<1e-10
    return dict(validation=validation,signals=signals,layout=layouts,answers=answers,
                targets=targets,tv=tv,choices=choices)


def gather(values,choice):
    index = np.choose(choice//4, [3,0,1,0,2])
    assert np.array_equal(np.array(LEVELS)[index],choice)
    return np.take_along_axis(values,index[...,None],axis=-1)[...,0]


def work(layout,choice,name):
    c,d,probes,known = np.moveaxis(layout,-1,0)
    active = name not in NAMES[:3]
    # Actual key and value reads on the deployed path, including all discarded probes.
    discarded = np.where(active & (choice!=4),4*c,0)
    detail = np.where(choice==0,d,choice*c)
    keys = probes+known+discarded+detail
    values = known+detail
    decisions = c if active else np.zeros_like(c)
    units = keys+values+decisions
    fixed = probes+2*known+16*c
    balance = np.cumsum(fixed-units,axis=-1)
    if active:
        assert balance.min()>=0
        if not name.startswith('Exact'):
            assert np.all(balance[...,-1]==0) and np.all(units<=probes+2*known+37*c)
    return dict(units=units,keys=keys,values=values,gate=decisions,discarded=discarded,
                coarse=4*decisions,route=probes,common_exact=known,balance=balance)


def summarize(data):
    err = np.square(data['answers']-data['targets'][...,None,:]).sum(-1)
    norm = np.square(data['targets']).sum(-1)
    tail = np.argsort(np.argsort(-err[...,0],axis=-1,kind='stable'),axis=-1)<13
    assert np.all(tail.sum(-1)==13) and norm.min()>0
    out = {}
    for m,name in enumerate(NAMES):
        level = data['choices'][...,m]
        e = gather(err,level)
        tv = gather(data['tv'],level)
        w = work(data['layout'],level,name)
        high = (level==16)|(level==0)
        rms = lambda mask: float(np.sqrt(e[mask].sum()/norm[mask].sum()))
        rec = dict(rms=rms(...),tail=rms(tail),ordinary=rms(~tail),tv=float(tv.mean()),
                   p95=float(np.percentile(np.sqrt(e/norm),95)),
                   high=int(high.sum()),tail_high=int(high[tail].sum()),
                   dense=int((level==0).sum()),tail_dense=int((level[tail]==0).sum()),
                   peak=int(w['units'].max()),total=int(w['units'].sum()),
                   tail_mean=float(w['units'][tail].mean()),ordinary_mean=float(w['units'][~tail].mean()),
                   mean={k:float(v.mean()) for k,v in w.items() if k!='balance'},
                   bank_max=int(w['balance'].max()),bank_min=int(w['balance'].min()),
                   remainder=int(w['balance'][...,-1].sum()))
        out[name] = rec
    fixed,main,random = (out[k] for k in ('Time8','Disagree','Random'))
    checks = dict(matched=main['total']==fixed['total']==random['total'] and main['bank_min']>=0,
                  overall=main['rms']<=.98*fixed['rms'],random=main['rms']<=.98*random['rms'],
                  tail=main['tail']<=.95*fixed['tail'],ordinary=main['ordinary']<=1.02*fixed['ordinary'])
    assert checks['matched'] and all(out['Oracle']['rms']<=out[k]['rms']+1e-12
                                     for k in LIVE if not k.startswith('Exact'))
    return dict(results=out,checks=checks,passed=all(checks.values()),rows=int(norm.size),tail=int(tail.sum()))


def main(mode,out,old,workers):
    start = time.monotonic()
    info = bind(old)
    folder = old/'pack'
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode=='preflight':
        b.write(setup,dict(info,observations=preflight(folder)))
        return
    verify = mode=='verify'
    assert mode in ('run','verify') and all(b.load(setup)[k]==v for k,v in info.items())
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed in SEEDS:
            jobs = [(folder,seed,l,h) for l,h in np.ndindex(4,4)]
            rows = list(pool.map(job,jobs))
            arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
            assert all(np.isfinite(v).all() for v in arrays.values())
            path = out/f'{seed}.npz'
            if not verify:
                np.savez(path,**arrays)
            with np.load(path) as stored:
                assert set(stored.files)==set(arrays)
                for k,v in arrays.items():
                    np.testing.assert_array_equal(v,stored[k])
            record = dict(summarize(arrays),sha=b.digest(path))
            results[str(seed)] = record
            print(seed,record['checks'],round(time.monotonic()-start,2),'s',flush=True)
            for k,v in record['results'].items():
                print(k,*[round(v[m],6) for m in ('rms','tail','ordinary','p95','tv','total','peak')],flush=True)
    passes = sum(v['passed'] for v in results.values())
    obj = dict(setup=b.digest(setup),names=list(NAMES),levels=list(LEVELS),windows=list(WINDOWS),
               records=results,decision=['negative','inconclusive','success'][passes],
               prefix_bytes_per_head=2*8192*2*64*8,merges_per_head=8191)
    if verify:
        assert obj==b.load(out/'scores.json')
    b.write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],round(time.monotonic()-start,2),'s',flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:4]),int(sys.argv[4]))
