"""F310. Recount archive searches, interventions and confidence bounds on CPU."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load

DIMS = (48,2,8)
CAT = np.arange(8)
RNG = np.random.default_rng(3101)
DRAWS = np.column_stack([RNG.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def interval(x,value):
    assert len(x)==48 and np.isfinite(x).all()
    per = x.reshape(48,-1).mean(1)
    same(per,value['episodes'])
    same(per.mean(),value['estimate'])
    same(np.percentile(per[DRAWS].mean(1),[2.5,97.5]),value['ci95'])
    return per


def win(rows):
    mask = np.max(rows,axis=-1,keepdims=True)-rows<=1e-9
    return mask/mask.sum(axis=-1,keepdims=True)


def ranks(sim):
    # Class k appears at column k+r on variant r. Build a separate
    # array with the candidate context and marker as the last two axes.
    m = np.empty((*DIMS,8,8),float)
    shifted = []
    for j in range(8):
        s = sim[0 if j==0 else j+1]
        loc = (CAT+j)%8
        m[...,loc,CAT] = s[...,loc]
        if j:
            shifted.append(win(s)[...,loc])
    return dict(intact=win(sim[0]),neutral=win(sim[1]),
                rotated=np.mean(shifted,0),fixed=win(m).mean(-2))


def rescore(f,name,view):
    sim = f['sim']
    if 'center' in f:
        if 'wire' in f:
            x = f['wire'].view('<f2').reshape(9,*DIMS,512)
        else:
            x = f['features']
        rows = x[0].reshape(768,-1)
        frequency = np.unique(rows,axis=0,return_counts=True)[1]
        assert len(frequency)==view['unique']
        same(frequency.max()/768,view['largest'])
        same(np.sum(np.var(rows.astype(float),axis=0)),view['variance'])
        z = x.astype(float)-f['center']
        z /= np.sqrt((z*z).sum(-1,keepdims=True))
        for i in range(9):
            same(sim[i],np.einsum('abcj,abdj->abcd',z[int(i==1)],z[i,:,::-1]))
    all_votes = ranks(sim)
    rates = {}
    for k,w in all_votes.items():
        hit = w[...,CAT,CAT]
        rates[k] = interval(hit,view[k])
        if k=='intact':
            same(w.mean((0,1)),view['confusion'])
            same(hit.mean((0,1)),view['families'])
            same(hit.mean((0,2)),view['directions'])
            assert np.count_nonzero(w.max(-1)<1)==view['ties']
    return rates,all_votes['intact'][...,CAT,CAT]


def readback(x,pos,y,hit,view):
    eq = x==y
    exact = eq.all(-1)
    g,s,c = np.indices(DIMS)
    marker = eq[g,s,c,pos]
    return {k:interval(v,view[k]) for k,v in dict(token=eq,exact=exact,marker=marker,
            uniform=exact*.125,joint=hit*exact[:,::-1],marker_return=hit*marker[:,::-1],
            donor=x==y[:,:,(CAT-1)%8]).items()}


def gate(s,calculated):
    verdict = {}
    for name in ('Adjacent','Protected'):
        v = s['views'][name]
        a = calculated[name]['intact']
        p = s['paired'][name]
        for k,w in p.items():
            b = calculated[name]['neutral'] if k=='neutral' else calculated[k]['intact']
            interval(a-b,w)
        verdict[name] = bool(np.mean(a)>=.25 and v['intact']['ci95'][0]>.125 and
            min(v['directions'])>.125 and (np.array(v['families'])>.125).sum()>=6
            and v['largest']<=.05 and v['variance']>=.001
            and all(p[k]['ci95'][0]>0 for k in ('Rotate','neutral','Mean','Trigram')))
    p = s['paired']['joint']
    v = calculated['Protected']
    interval(v['joint']-v['uniform'],p['uniform'])
    interval(v['joint']-calculated['Adjacent']['joint'],p['adjacent'])
    verdict['combined'] = bool(verdict['Protected'] and v['joint'].mean()>.20 and
        v['marker'].mean()>.90 and p['adjacent']['ci95'][0]>0 and p['uniform']['ci95'][0]>0)
    assert verdict==s['checks']
    assert s['decision']==('success' if verdict['Adjacent'] else 'negative')


def main(out,*inputs):
    s,meta = load(out/'verified.json'),load(out/'setup.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    for num,root in zip((257,258,263,284,289,290,299,303,309),inputs,strict=True):
        assert meta['f'+str(num)]==digest(root/'verified.json')
    for k,h in meta['code'].items():
        assert digest(Path(__file__).with_name(k+'.py'))==h
    assert min(meta['earlier'].values())>=.98
    assert digest(out/'examples.json')==s['examples']
    for k,h in s['raw'].items():
        assert h==digest(out/(k+'.npz'))
    with np.load(inputs[-1]/'panel.npz') as data:
        src = data['ids']
        pos = data['pos']
        neutral = data['neutral'].item()
    with np.load(out/'edits.npz') as f:
        np.testing.assert_array_equal(pos,f['pos'])
        x = f['ids']
    for i in range(9):
        expected = src.copy()
        for g,j,c in np.ndindex(DIMS):
            if i:
                origin = (c-i+1)%8
                expected[g,j,c,pos[g,j,c]] = neutral if i==1 else src[g,j,origin,pos[g,j,origin]]
        np.testing.assert_array_equal(expected,x[i])
    calculated = {}
    for name,view in s['views'].items():
        with np.load(out/(name+'.npz')) as f:
            rates,hit = rescore(f,name,view)
            if 'decoded' in f:
                rates.update(readback(src,pos,f['decoded'],hit,view))
            calculated[name] = rates
    gate(s,calculated)
    print('F310 independent CPU recount passed',s['checks'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
