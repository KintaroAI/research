"""F518. Exchange the two permissions as a single unit within each stratum."""
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00506-recsa-stratify.json'
CODE = ['recsa_stratify','test_recsa_stratify','audit518','subword_common']
CASES = ['Lead','Gap']
STRATA = ['medium','far','transfer']
eq = np.testing.assert_array_equal


def win(z):
    return ((z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])).astype(int)


def sources(base):
    ref = load(base/'verified.json')
    assert ref==load(base/'scores.json') and ref['setup']==digest(base/'setup.json')
    assert ref['raw']==digest(base/'outputs.npz')
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    modules = load(base/'setup.json')['code']
    for k,h in modules.items():
        assert h==digest(HERE/(k+'.py'))
    modules.update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg = dict(spec_sha256=digest(SPEC),f517=digest(base/'verified.json'),code=modules,numpy=np.__version__)
    data = dict(np.load(base/'outputs.npz'))
    chosen = data['chosen']
    assert len(np.unique(chosen))==len(chosen)==384 and chosen.min()>=0 and chosen.max()<512
    strata = np.minimum(chosen//128,2)
    eq(np.bincount(strata),[96,96,192])
    assert np.all((strata==2)!=(np.roll(strata,192)==2))
    records = []
    gain = 0
    for case in CASES:
        h = data[case+'hard']
        assert h.dtype==bool and h.sum()==ref[case]['accept']
        a,b = (data[case+k+'_scores'] for k in ('Local','Group'))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        for k,choice in [('Choose',h),('Rotate',np.roll(h,192))]:
            z = np.where(choice[:,None,None],b,a)
            eq(z,data[case+k+'_scores'])
            assert win(z).sum()==ref[case][k]['pairs']
            gain += (1 if k=='Choose' else -1)*win(z).sum()
        records.append((h,win(a),win(b)))
    assert gain==ref['Choose']['assigned'][0]==13
    return cfg,dict(chosen=chosen,strata=strata,hard=np.stack([r[0] for r in records],1),
                    local=np.stack([r[1] for r in records],1),group=np.stack([r[2] for r in records],1))


def assignments(strata,draws=10000):
    rng = np.random.default_rng(5181)
    idx = np.empty((draws,len(strata)),dtype=np.int16)
    for g in np.unique(strata):
        subset = np.flatnonzero(strata==g)
        rows = np.broadcast_to(subset,(draws,len(subset)))
        ix = rng.permuted(rows,axis=1)
        eq(np.sort(ix,axis=1),rows)
        idx[:,subset] = ix
    assert (strata[idx]==strata).all()
    return idx


def expect(local,group,hard):
    return Fraction(int(local.sum()))+Fraction(int((group-local).sum())*int(hard.sum()),len(local))


def judge(advantage,p):
    if advantage<5:
        return 'negative'
    return 'success' if p<.05 else 'inconclusive'


def study(a):
    h,x,y = a['hard'],a['local'],a['group']
    ix = a['assignments'] = assignments(a['strata'])
    totals = a['totals'] = np.where(h[ix],y,x).sum((1,2))
    observed = np.where(h,y,x)
    table = {}
    expected = Fraction()
    for i,group in enumerate(STRATA):
        rows = table[group] = {}
        sl = a['strata']==i
        for j,case in enumerate(CASES):
            e = expect(x[sl,j],y[sl,j],h[sl,j])
            expected += e
            rows[case] = dict(choose=int(observed[sl,j].sum()),expected=float(e),
                              opens=int(h[sl,j].sum()),n=int(sl.sum()))
    actual = int(observed.sum())
    hits = int((totals>=actual).sum())
    p = (hits+1)/(len(totals)+1)
    return dict(table=table,expected=float(expected),exact=str(expected),choose=actual,
                advantage=float(actual-expected),at_least=hits,p=p,average=float(totals.mean()),
                decision=judge(actual-expected,p))


def main(mode,out,base):
    cfg,a = sources(base)
    path = out/'setup.json'
    if mode=='preflight':
        from test_recsa_stratify import fixtures
        fixtures()
        out.mkdir(exist_ok=True,parents=True)
        cfg['observations'] = observations(SPEC,dict(archive=(0,1),strata=(0,384),choices=(0,768),
                                                       expectation=(0,6),gates=(0,4)))
        write(path,cfg)
        print('Matched F517 hard scores, rotation, strata, exhaustive expectation and gates')
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and not any(o['value'] for o in setup['observations'])
    result = study(a)
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**a)
    else:
        with np.load(file) as old:
            assert set(old.files)==set(a)
            for k,v in a.items():
                eq(v,old[k],strict=True)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(**result,raw=digest(file),setup=digest(path)))
    print(result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
