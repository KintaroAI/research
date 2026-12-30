"""F290. Paired natural neighborhoods, single-word interventions and pooled retrieval."""
from functools import lru_cache
from itertools import permutations
import re
import numpy as np

from neighbor_panel import TAGS
import keyrate_probe as rate

TOL = 1e-9
RATES = (3,12,48)
ARMS = ('Next','Synopsis','Shift')
COMPACT = {arm+str(width):arm for arm in ARMS[:2] for width in RATES}
ORDERS = np.array(list(permutations(range(4))))
Q = np.arange(336).reshape(42,2,4)


@lru_cache(maxsize=2)
def draws(n):
    rng = np.random.default_rng(2901)
    return np.column_stack([k+2*rng.integers(n//2,size=(5000,n//2)) for k in (0,1)])


def interval(values):
    per = values.reshape(len(values),-1).mean(1)
    return dict(estimate=float(per.mean()),episodes=per.tolist(),
                ci95=np.quantile(per[draws(len(per))].mean(1),[.025,.975]).tolist())


def delta(a,b):
    return interval(np.array(a['episodes'])-b['episodes'])


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)


def lexical(panel,freq):
    texts = [s.casefold() for s in panel['text']]
    words = [set(re.findall('[a-z]+',s)) for s in texts]
    grams = [set(zip(s,s[1:],s[2:])) for s in texts]
    def jac(rows):
        return np.array([[len(a&b)/len(a|b) for b in rows] for a in rows])
    ids = panel['ids'][0]
    x = np.log(1.+np.array(freq)[ids[np.arange(len(ids)),panel['pos']]])
    return dict(Words=jac(words),Trigram=jac(grams),Frequency=-np.abs(x[:,None]-x[None,:]),
                Aligned=(ids[:,None]==ids[None,:]).mean(2))


def scores(vectors=None,sim=None):
    """Match each query separately. No labels enter the matrix product."""
    if sim is None:
        a = normalize(vectors)
        sim = a[0]@a[0].T
    assert sim.shape==(336,336) and np.isfinite(sim).all()
    out = dict(intact=sim[Q[:,:,:,None],Q[:,::-1,None,:]])
    if vectors is not None and len(vectors)>1:
        z = a.reshape(len(TAGS),42,2,4,-1)
        def cross(left,right):
            return z[left] @ z[right,:,::-1].swapaxes(-1,-2)
        for j in (1,2,8,9,10):
            out[TAGS[j]] = cross(j,j)
        out['same'] = cross(0,3)
        out['fixed'] = np.stack([cross(0,k) for k in range(4,8)],axis=-1)
    return sim,out


def vote(x):
    mask = x>=x.max(axis=-1,keepdims=True)-TOL
    return mask/mask.sum(axis=-1,keepdims=True)


def matched(values,exact=None):
    # Expand the optional fourth axis over the four alternative candidate contexts.
    w = vote(values)
    if w.ndim==4:
        w = w[:,:,:,None,:]
    wins = (w*np.eye(4)[None,None,:,None,:]).sum(-1)
    result = dict(**interval(wins),strict=int((wins==1).sum()),ties=int((w.max(-1)<1).sum()),
                  directions=wins.mean((0,2,3)).tolist(),orientations=[float(wins[i::2].mean()) for i in (0,1)],
                  families=wins.mean((0,1,3)).tolist())
    if exact is not None:
        # Availability refers to the true destination read by a separate F263 archive.
        available = exact.reshape(len(values),2,4)[:,::-1]
        joint = wins[:,:,:,0]*available
        result.update(joint=interval(joint),uniform=float(available.mean()/4),
                      joint_gain=interval(joint-available/4))
        left,right = w.mean((0,3))
        confusion = (left+right.T)/8
        rank = confusion[np.arange(4),ORDERS].sum(1)
        assert abs(rank[0]-result['estimate'])<1.e-12
        result.update(confusion=w.mean((0,1,3)).tolist(),mapping=rank.tolist(),
                      rank=int(1+(rank>rank[0]+TOL).sum()),tied_mappings=int((abs(rank-rank[0])<=TOL).sum()))
    return result


def pool(sim,eligible,n):
    q = Q[:n,:,:,None,None]
    dest = Q[:n].transpose(1,0,2)[None,::-1,None,:,:]
    allow = eligible[:n,:,:,:n]
    assert allow.sum(3).min()>=2
    z = np.where(allow[...,None],sim[q,dest],-np.inf).reshape(n,2,4,-1)
    label = np.arange(z.shape[-1])%4==np.arange(4)[:,None]
    info = dict(min_galleries=int(allow.sum(-1).min()))
    for k in (1,5):
        boundary = np.partition(z,-k,axis=-1)[...,-k,None]
        above = z>boundary+TOL
        ties = abs(z-boundary)<=TOL
        residual = (k-above.sum(-1,keepdims=True))/ties.sum(-1,keepdims=True)
        mass = above+ties*residual
        info['p'+str(k)] = interval((mass*label).sum(-1)/k)
    nearest = np.take_along_axis(dest.reshape(1,2,1,-1),
                                 np.argsort(-z,kind='stable',axis=-1)[...,:5],axis=-1)
    return info,nearest.reshape(-1,5)


def measure(sim,choices,panel,decoded):
    result = {}
    for subset,n in [('strict',20),('full',42)]:
        exact = (decoded==panel['ids'][0]).all(1)[:8*n]
        rec = result[subset] = {k:matched(v[:n],exact if k=='intact' else None) for k,v in choices.items()}
        rec['pool'],nearest = pool(sim,panel['pool'],n)
        if 'neutral' in choices:
            rec['over_neutral'] = delta(rec['intact'],rec['neutral'])
            rec['name_effect'] = delta(rec['name_match'],rec['name_rotate'])
    return result,nearest


def spread(wire,x,symbols=None):
    return rate.describe(np.ascontiguousarray(wire[:336]).view('u1'),x[:336],None if symbols is None else symbols[:336])


def finish(views):
    scores = {k:v['full']['intact'] for k,v in views.items()}
    checks,paired = {},{}
    for key in ('Synopsis','Next',*COMPACT):
        arm = COMPACT.get(key,key)
        full = views[key]['full']
        rec = scores[key]
        gap = paired[key] = {k:delta(rec,s) for k,s in scores.items() if k!=key}
        gates = dict(rate=rec['estimate']>=.4,lower=rec['ci95'][0]>.25,
                     directions=min(rec['directions'])>.25,orientations=min(rec['orientations'])>.25,
                     pool=full['pool']['p5']['estimate']>.25,spread=not views[key]['spread']['collapsed'],
                     neutral=full['over_neutral']['ci95'][0]>0)
        gates.update({k:gap[k]['ci95'][0]>0 for k in ('Shift','Mean','Trigram')})
        if key in COMPACT:
            gates['retained'] = gap[arm]['ci95'][0]>-.05
        checks[key] = gates
    passed = {k:all(v.values()) for k,v in checks.items()}
    return dict(checks=checks,passed=passed,paired=paired,decision='success' if passed['Synopsis'] else 'negative')
