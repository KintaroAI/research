"""F182. Increase the exact read budget without restarting a search."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np

import attention_benchmark as b
import attention_replay as a
import attention_sharing as sharing
from attention_progressive import Search, roots
from attention_budget_page import render

SPEC = b.HERE.parent/'tasks/00170-attention-budget.json'
BUDGETS = [0,1,2,4,8,16,32,64,128,248]
NAMES = ['Search','Recent','Permuted']
POS = np.arange(8064,8192)
# The final six diagnostics are available to a policy before evaluating the dense answer.
FIELDS = ['error2','norm2','tv','peak','exact_mass','summaries','probes',
          'remaining','largest','movement','visible_norm','diversity','score_range']
F = {k:i for i,k in enumerate(FIELDS)}
_rng = np.random.default_rng(182)
FLIP = {x//32:int(_rng.integers(1,w//32)) for x,w in roots(7936,32)}


def bind(old):
    info = sharing.bind(old)
    assert b.load(SPEC)['plan_sha256']==b.digest(SPEC.with_suffix('.md'))
    info['spec_sha256'] = b.digest(SPEC)
    for n in ('attention_budget','attention_progressive','attention_budget_page'):
        info['code'][n] = b.digest(b.HERE/(n+'.py'))
    return info


def one(prefix, query, *, example=False):
    """Selectors never receive the reference. Score after each increment."""
    q = np.asarray(query,np.float64)
    full,y = a.dense(q,prefix.tree[prefix.capacity:prefix.capacity+prefix.length])
    leaf_mass = full[:7936].reshape(248,32).sum(1)
    peak = leaf_mass.argmax()
    obs = np.empty((3,len(BUDGETS),len(FIELDS)))
    search = Search(q,a.Memory(prefix))
    recent = Search(q,a.Memory(prefix),recent=True)
    details = dict(cut=7936,full=full.tolist(),steps=[]) if example else {}
    prev = [None]*3
    for i,n in enumerate(BUDGETS):
        search.refine(n)
        recent.refine(n)
        for j,(s,flip) in enumerate(((search,None),(recent,None),(search,FLIP))):
            cells = s.cells(flip)
            assert s.limit==248 and cells[:,1].sum()==7936
            z,x,w,p,k,u = a.attend(q,s.mem,cells,n)
            assert k==n*32 and s.mem.probe_tokens==0
            weights = a.expand(prefix.length,x,w,p)
            assert abs(weights.sum()-1)<1e-12
            tv = .5*abs(full-weights).sum()
            known = cells[:k:32,0]//32
            if n==248:
                assert max(tv,abs(z-y).max())<=1e-10
            vote = p[k:k+u]
            shift = 0. if i==0 else np.linalg.norm(z-prev[j])
            prev[j] = z
            # Value dispersion among active summary votes can be accumulated in the read.
            diversity = score_range = 0.
            if u:
                ids = prefix.positions(x[k:k+u],w[k:k+u])
                v = prefix.tree[ids,1]
                diversity = vote @ np.square(v-z).sum(1)
                scores = np.log(vote/w[k:k+u])
                score_range = np.ptp(scores)
            err = np.square(z-y).sum()
            obs[j,i] = (err, y@y, tv, peak in known, leaf_mass[known].sum()/leaf_mass.sum(),
                         u, s.mem.probes, vote.sum(), vote.max(initial=0.), shift,
                         np.linalg.norm(z), diversity, score_range)
            if example and j==0:
                details['steps'].append(dict(p=weights.tolist(),opened=known.tolist(),cells=int(u),
                     probes=int(s.mem.probes),tv=float(tv),rrmse=float(np.sqrt(err/(y@y)))))
    assert np.array_equal(obs[0,:,5:7], obs[2,:,5:7])
    assert np.array_equal(obs[0,0,:6],obs[2,0,:6])
    assert np.isfinite(obs).all()
    return obs, details


def reference(z, cut=7936):
    """Separate implementation using means of the raw rows, no heap or stored tree."""
    q = z[-1,0].astype(float)
    def item(x,w):
        return -(z[x:x+w,1].mean(0,dtype=float) @ q),x,w
    choices = [item(*pair) for pair in roots(cut,32)]
    order = []
    while choices:
        node = min(choices)
        choices.remove(node)
        _,x,w = node
        while w>32:
            w //= 2
            left,right = sorted([item(x,w),item(x+w,w)])
            choices.append(right)
            x=left[1]
        order.append(x//32)
    return order


def control(z):
    t = 8123
    def read(raw):
        pre = a.Prefix(8192,64)
        pre.extend(raw[:t+1,1:])
        s = Search(raw[t,0],a.Memory(pre)).refine(248)
        assert s.opened==reference(raw[:t+1])
        return one(pre,raw[t,0])[0]
    vals = read(z)
    edit = z.copy()
    edit[t+1:] = np.nan
    diff = abs(read(edit)-vals).max()
    return diff,max(vals[:,-1,2].max(),np.sqrt(vals[:,-1,0].max()))


def fixtures():
    z = np.random.default_rng(182).standard_normal((8192,3,8))
    z[:,1] = 0
    z[-1,0] = 1
    def read():
        pre = a.Prefix(8192,8)
        pre.extend(z[:,1:])
        return one(pre,z[-1,0])[0]
    uniform = read()
    z[123,1] = 20
    z[123,2] = 5
    spike = read()
    return max(uniform[:,:,2].max(),np.sqrt(uniform[:,:,0].max())),spike[0,0,2]


def preflight(folder):
    rows=[]
    for case in b.CASES:
        outputs = np.load(folder/f'{case}-outputs.npy',mmap_mode='r')
        worst = 0.
        for l in range(4):
            for h in range(4):
                z,_ = a.load_head(folder,case,l+1,h+1)
                z = np.asarray(z,float)
                score = (z[POS,0] @ z[:,1].T)/8
                score[np.arange(8192)>POS[:,None]] = -np.inf
                p = np.exp(score-score.max(1,keepdims=True))
                ans = (p/p.sum(1,keepdims=True)) @ z[:,2]
                worst = max(worst,abs(ans-outputs[l,h,POS]).max())
        detail = (worst,*control(z))
        print(case,'native, future, endpoint',detail,flush=True)
        rows.append(detail)
    uniform,spike = fixtures()
    nat,future,end = np.max(rows,axis=0)
    vals = [(0,4),(0,30),(uniform,30),(spike,1),(nat,8192),(end,12),(future,12),(0,4)]
    spec = b.load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    assert nat<=.0001 and max(future,end,uniform)<=1e-10 and spike>.1
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(gates,vals,strict=True)]


def job(args):
    folder,case,l,h,partial = args
    z,_ = a.load_head(folder,case,l+1,h+1)
    pre = a.Prefix(8192,64)
    out = []
    for t in (POS[[0,63,127]] if partial else POS):
        pre.extend(z[pre.length:t+1,1:])
        out.append(one(pre,z[t,0])[0])
    return np.array(out)


def metrics(x):
    """All rows for one policy, [rows,budget,field]."""
    means=x.mean(0)
    rr = np.sqrt(means[:,0]/means[:,1])
    worse = (np.diff(x[:,:,0],axis=1)>1e-14).mean(0)
    return dict(rrmse=rr.tolist(),tv=means[:,2].tolist(),peak=means[:,3].tolist(),
                mass=means[:,4].tolist(),probes=means[:,6].tolist(),
                reads=(np.array(BUDGETS)*32+means[:,5]).tolist(),worse=worse.tolist())


def aggregate(data):
    rows = data.reshape(-1,len(NAMES),len(BUDGETS),len(FIELDS))
    rec={name:metrics(rows[:,j]) for j,name in enumerate(NAMES)}
    rr = rec['Search']['rrmse']
    tests = [rr[6]<=.5*rr[0]]+[rr[5]<=.90*rec[name]['rrmse'][5] for name in NAMES[1:]]
    assert max(r['rrmse'][-1] for r in rec.values())<1e-10
    return dict(methods=rec,tests=tests,passed=all(tests))


def page(folder,results):
    case='report-1461'
    z,text=a.load_head(folder,case,2,1)
    pre=a.Prefix(8192,64)
    pre.extend(z[:,1:])
    _,ex=one(pre,z[-1,0],example=True)
    ex.update(seed=1461,layer=2,head=1,text=bytes(text).decode('latin1'))
    series = [dict(seed=seed,method=name,**results[f'report-{seed}']['methods'][name])
              for seed in (1461,1462) for name in NAMES[:2]]
    return render(dict(budgets=BUDGETS,series=series,example=ex))


def main(mode,out,old,workers):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    start = time.monotonic()
    folder = old/'pack'
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    info = bind(old)
    if mode=='preflight':
        b.write(setup,dict(info,observations=preflight(folder)))
        return
    verify = mode=='verify'
    assert mode in ('run','verify') and all(b.load(setup)[k]==v for k,v in info.items())
    results={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case in b.CASES:
            path=out/(case+'.npy')
            tasks = [(folder,case,l,h,verify) for l in range(4) for h in range(4)]
            data=np.stack(list(pool.map(job,tasks))).reshape(4,4,-1,3,10,len(FIELDS))
            if verify:
                saved=np.load(path,allow_pickle=False)
                np.testing.assert_array_equal(data,saved[:,:,[0,63,127]])
                data=saved
            else:
                np.save(path,data)
            assert data.shape==(4,4,128,3,10,len(FIELDS))
            assert np.max(data[:,:,:,:,-1,2])<=1e-10
            assert np.max(data[:,:,:,:,-1,0])<=1e-20
            results[case]=dict(aggregate(data),sha=b.digest(path))
            print(case,results[case]['tests'],round(time.monotonic()-start,2),'s',flush=True)
            for name,r in results[case]['methods'].items():
                print(name,'RMS',np.round(r['rrmse'],5),flush=True)
    html=out/'comparison.html'
    content=page(folder,results)
    if verify:
        assert html.read_text()==content
    else:
        html.write_text(content)
    passes=sum(results[f'report-{s}']['passed'] for s in (1461,1462))
    result=dict(setup=b.digest(setup),budgets=BUDGETS,methods=NAMES,fields=FIELDS,results=results,
                decision=['negative','inconclusive','success'][passes],page=b.digest(html))
    if verify:
        assert b.load(out/'scores.json')==result
    b.write(out/('verified.json' if verify else 'scores.json'),result)
    print(mode,result['decision'],round(time.monotonic()-start,2),'s')


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:4]),int(sys.argv[4]))
