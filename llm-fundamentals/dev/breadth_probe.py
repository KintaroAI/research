"""F310. Compare eight alternatives across changed stories and physical positions."""
from functools import lru_cache

import numpy as np

TOL = 1e-9
MODELS = ('Adjacent','Rotate','Protected','Next','Synopsis','Both','Mean')
ARMS = ('Adjacent','Rotate','Protected')
SHAPE = (48,2,8)
ROUTE = np.arange(8)


def edit(data):
    original, pos = data['ids'],data['pos']
    assert original.shape==(*SHAPE,16) and pos.shape==SHAPE
    assert original.max()<10000 and set(np.unique(pos))=={4,11}
    assert np.all(pos==pos[:,:,:1]) and (pos[:,0]+pos[:,1]==15).all()
    markers = data['markers']
    assert markers.shape==(8,4) and len(np.unique(markers))==32
    assert data['neutral'].item() not in markers
    target = np.take_along_axis(original,pos[...,None],3)[...,0]
    assert (target[:,0]!=target[:,1]).all()
    for column in range(8):
        for offset in (4,11):
            mask = pos[:,0,column]==offset
            assert mask.sum()==24
            pairs = target[mask,:,column]
            for a in markers[column]:
                for b in markers[column]:
                    assert np.sum((pairs[:,0]==a)&(pairs[:,1]==b))==2*int(a!=b)
    groups = [original.copy() for _ in range(9)]
    for r in range(8):
        x = groups[1+r]
        word = (np.roll(target,r,axis=2) if r else np.full_like(target,data['neutral'].item()))
        np.put_along_axis(x,pos[...,None],word[...,None],axis=3)
        assert (x!=original).sum()==768 and np.array_equal(np.take_along_axis(x,pos[...,None],3)[...,0],word)
    return np.stack(groups)


def center(x,mean):
    x = x.astype('f8')-mean
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(x).all() and (norm>0).all()
    return x / norm


def cross(x,mean):
    y = center(x,mean)
    q = y[[0,1,0,0,0,0,0,0,0]]
    return q @ y[:,:,::-1].swapaxes(-1,-2)


def lexical(ids,pieces,freq,pos):
    def terms(row):
        text = b''.join(pieces[i] for i in row).decode().casefold()
        return set(zip(text,text[1:],text[2:]))
    grams = [terms(row) for row in ids.reshape(-1,16)]
    result = np.empty((9,*SHAPE,8))
    for mode,i,j,k in np.ndindex(9,*SHAPE):
        q = grams[((int(mode==1)*48+i)*2+j)*8+k]
        for other in range(8):
            c = grams[((mode*48+i)*2+1-j)*8+other]
            result[mode,i,j,k,other] = len(q&c)/max(1,len(q|c))
    marker = np.take_along_axis(ids,pos[None,...,None],4)[...,0]
    x = np.log1p(np.asarray(freq,dtype='f8')[marker])
    q = x[[0,1,0,0,0,0,0,0,0]]
    return dict(Trigram=result, Frequency=-np.abs(q[...,None]-x[:,:,::-1,None,:]))


def votes(score):
    assert np.isfinite(score).all()
    mask = score>=score.max(-1,keepdims=True)-TOL
    return mask/mask.sum(-1,keepdims=True)


def assess(sim):
    assert sim.shape==(9,*SHAPE,8)
    variants = [sim[0],*sim[2:]]
    # Restore the original class order. Marker k was moved to position k+r.
    moved = [np.roll(s,-r,axis=-1) for r,s in enumerate(variants)]
    # At one fixed destination context c, word k is present in rotation c-k.
    fixed = [np.stack([variants[(c-k)%8][...,c] for k in ROUTE],axis=-1) for c in ROUTE]
    return dict(intact=votes(sim[0]),neutral=votes(sim[1]),rotated=votes(np.stack(moved[1:])).mean(0),
                fixed=votes(np.stack(fixed)).mean(0))


@lru_cache
def draws():
    rng = np.random.default_rng(3101)
    return np.hstack([j+2*rng.integers(24,size=(5000,24)) for j in (0,1)])


def interval(y):
    per = y.reshape(48,-1).mean(1)
    return dict(estimate=float(per.mean()),episodes=per.tolist(),
                ci95=np.quantile(per[draws()].mean(1),[.025,.975]).tolist())


def delta(a,b):
    return interval(np.asarray(a['episodes'])-np.asarray(b['episodes']))


def performance(sim, representations=None, source=None, decoded=None, pos=None):
    table = assess(sim)
    hits = table['intact'].diagonal(axis1=-2,axis2=-1)
    out = {mode:interval(w.diagonal(axis1=-2,axis2=-1)) for mode,w in table.items()}
    out.update(directions=hits.mean((0,2)).tolist(),families=hits.mean((0,1)).tolist(),
               confusion=table['intact'].mean((0,1)).tolist(),
               ties=int(np.sum(table['intact'].max(-1)<1)))
    if representations is not None:
        first = representations[0].reshape(768,-1)
        n = np.unique(first,axis=0,return_counts=True)[1]
        out.update(unique=len(n),largest=float(n.max()/768),
                   variance=float(first.astype('f8').var(0).sum()))
    if decoded is not None:
        assert decoded.shape==source.shape==(*SHAPE,16)
        ok = source==decoded
        marker = np.take_along_axis(ok,pos[...,None],3)[...,0]
        exact = ok.all(-1)
        out.update(marker=interval(marker), exact=interval(exact), token=interval(ok),
                   marker_return=interval(hits*marker[:,::-1]), joint=interval(hits*exact[:,::-1]),
                   uniform=interval(exact/8),donor=interval(np.roll(decoded,1,axis=2)==source))
    return out


def decide(s):
    checks, paired = {}, {}
    for name in ('Adjacent','Protected'):
        v = s[name]
        r = v['intact']
        d = paired[name] = {k:delta(r,t['intact']) for k,t in s.items() if k!=name}
        d['neutral'] = delta(r,v['neutral'])
        checks[name] = bool(r['estimate']>=.25 and r['ci95'][0]>.125
                            and min(v['directions'])>.125
                            and sum(a>.125 for a in v['families'])>=6
                            and min(d[k]['ci95'][0] for k in ('neutral','Rotate','Mean','Trigram'))>0
                            and v['largest']<=.05 and v['variance']>=.001)
    p = s['Protected']
    d = paired['joint'] = dict(uniform=delta(p['joint'],p['uniform']),
                               adjacent=delta(p['joint'],s['Adjacent']['joint']))
    checks['combined'] = bool(checks['Protected'] and p['joint']['estimate']>.2 and
        p['marker']['estimate']>.9 and min(g['ci95'][0] for g in d.values())>0)
    return paired,checks
