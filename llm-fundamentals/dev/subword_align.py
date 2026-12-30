"""F318. Transport old words and edit differences using unrelated paired passages."""
from pathlib import Path
import sys

import numpy as np
import torch

import edit_panel as panel
import edit_scores as scores
import subword_borrow as previous
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,write
from subword_edits import read,send
from subword_integrity import store

SPEC = HERE.parent/'tasks/00306-subword-align.json'
MODULES = [*previous.MODULES,'subword_align','audit318','test_subword_align']
READERS = ('Uniform','Freeze')
SIZES = dict(Small=256,Mid=2048,Full=16384,Rotate=16384,Rigid=16384)


def examples(train,nouns,total=16384):
    draws = np.random.default_rng(3181).choice(len(train)-7,2*total,replace=False)
    windows = train[draws[:,None]+np.arange(8)]
    valid = ~np.isin(windows,nouns).any(1)
    used,first = set(),[]
    for i in np.flatnonzero(valid):
        if bytes(windows[i]) not in used:
            first.append(i)
            used.add(bytes(windows[i]))
            if len(used)==total:
                break
    assert len(used)==total
    return dict(starts=draws[first],ids=windows[first],nouns=nouns)


def estimate(x,y,method):
    """Fit in double precision. Only the saved float32 array is used later."""
    assert x.dtype==y.dtype==np.float64 and x.shape==y.shape
    m,n = x.mean(0),y.mean(0)
    a,b = x-m,y-n
    if method=='Rotate':
        b = np.roll(b,1,axis=0)
    target = a.T@b
    if method=='Rigid':
        u,_,vh = np.linalg.svd(target,full_matrices=False)
        matrix = u@vh
    else:
        reg = .01*len(a)/a.shape[1]
        matrix = np.linalg.solve(a.T@a+reg*np.eye(a.shape[1]),target)
    return np.vstack([matrix,n-m@matrix]).astype('<f4')


def apply(mapping,difference,now,old):
    matrix,bias = mapping[:-1],mapping[-1]
    edited,shifted = {},{}
    for name in previous.METHODS:
        delta = shifted[name] = difference[name].reshape(40,512)@matrix
        edited[name+'_wire'] = panel.project(now+np.repeat(delta,64,axis=0).reshape(-1,2,256),None)
    edited['Old_wire'] = panel.project((old.reshape(-1,512)@matrix+bias).reshape(-1,2,256),None)
    return edited,shifted['Direct']


def screens(exact,gaps,legacy):
    passed = (exact>=.75 and gaps['own']['ci95'][0]>-.05 and
              all(gaps[k]['estimate']>=.25 and gaps[k]['ci95'][0]>0
                  for k in ('untranslated','Rotate','Inverse','Unrelated')))
    good = (min(legacy['exact']['position'])>=.9 and min(legacy['noun']['position'])>=.95 and
            min(gaps[k]['ci95'][0] for k in ('read_untranslated','read_Rotate'))>0)
    return bool(passed),bool(good)


def controls():
    x = np.tile(np.vstack([np.eye(8),-np.eye(8)]),(4,1))
    y = np.roll(x,2,axis=1)+.15
    m = estimate(x,y,'Rigid')
    np.testing.assert_allclose(x@m[:-1]+m[-1],y,rtol=0,atol=1e-6)
    low = estimate(x[:2],y[:2],'Full')
    assert np.isfinite(low).all()
    assert np.linalg.norm(estimate(x,y,'Rotate')-m)>1.
    assert np.linalg.norm(estimate(x,y,'Small')-m)<.04
    measures = {k:{'position':[v,v]} for k,v in [('exact',.9),('noun',.95)]}
    gaps = {k:dict(estimate=.25,ci95=[.001,.5]) for k in
            ('untranslated','Rotate','Inverse','Unrelated','own','read_untranslated','read_Rotate')}
    assert screens(.75,gaps,measures)==(True,True)
    assert screens(.74,gaps,measures)==(False,True)
    gaps['read_Rotate']['ci95'][0] = 0.
    assert screens(.75,gaps,measures)==(True,False)
    gaps['own']['ci95'][0] = -.05
    assert screens(.75,gaps,measures)==(False,False)


def arrays(path):
    with np.load(path) as obj:
        return dict(obj)


def inputs(f257,f259,f296,f317):
    cfg = bind(f257,SPEC,MODULES)
    assert '3090' in cfg['device']
    for n,path in [(259,f259),(296,f296),(317,f317)]:
        r = load(path/'verified.json')
        h = load(path/'setup.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        for k in ('f257','f259','f296'):
            if k in cfg:
                assert h[k]==cfg[k]
        for k,v in h['code'].items():
            if k in cfg['code']:
                assert cfg['code'][k]==v
        if n==317:
            for k,v in r['raw'].items():
                assert digest(path/(k+'.npz'))==v
            assert h['device']==cfg['device']
            assert all(r['arms'][a]['direct_pass'] for a in ('F259Mean',*READERS))
        else:
            for arm in (READERS if n==296 else ('Mean',)):
                assert digest(path/(arm+'.pt'))==r['updates'][arm]['weights']
        cfg['f'+str(n)] = digest(path/'verified.json')
    ref,test = panel.panel(f257)
    data = arrays(f317/'panel.npz')
    np.testing.assert_array_equal(ref,data['ref'])
    np.testing.assert_array_equal(test,data['test'])
    nouns = np.unique(test[np.arange(len(test)),panel.POSITIONS])
    assert len(nouns)==20
    np.testing.assert_array_equal(nouns,np.unique(ref[np.arange(len(ref)),panel.POSITIONS]))
    cases = examples(stream(f257,'train'),nouns)
    assert not np.isin(cases['ids'],nouns).any()
    assert set(map(bytes,cases['ids'])).isdisjoint(map(bytes,np.vstack([ref,test])))
    cfg['anchor_rows'] = fingerprint(cases['ids'])
    return cfg,cases,ref,test


def prepare(out,cfg,cases,ref,test,f259,f296,f317,pre):
    for name in ('F259Mean',*READERS):
        model,_ = previous.instance(name,f259,None,f296)
        cases[name] = send(model,cases['ids'],None)
        if pre:
            packets = arrays(f317/(name+'.npz'))
            x = np.vstack([ref,test])
            wire = send(model,x,None)
            x.fill(0)
            np.testing.assert_array_equal(packets['source'],wire)
            prior,clean = np.split(wire,2)
            np.testing.assert_array_equal(read(model,prior,None),packets['reference'])
            np.testing.assert_array_equal(read(model,clean,None),packets['Plain'])
            np.testing.assert_array_equal(read(model,clean[::-1].copy(),None),packets['Plain'][::-1])
            if name=='F259Mean':
                donor = prior
            else:
                old = arrays(f317/(name+'-borrow.npz'))
                sent = previous.borrow(donor,clean)
                np.testing.assert_array_equal(sent['Direct'],old['Direct_wire'])
                np.testing.assert_array_equal(read(model,sent['Direct'],None),old['Direct'])
    cfg['anchors'] = store(out,'anchors',cases,not pre)


def saved(path,solution,replay):
    if not replay:
        with path.open('xb') as f:
            solution.tofile(f)
    assert path.stat().st_size==1050624
    matrix = np.fromfile(path,dtype='<f4').reshape(513,512)
    assert np.isfinite(matrix).all()
    np.testing.assert_array_equal(solution,matrix)
    return matrix.astype('f8')


def pairs(cases,name):
    return [panel.values(cases[k],None).reshape(-1,512) for k in ('F259Mean',name)]


def evaluate(out,cases,name,model,f317,ref,test,replay,raw):
    src = arrays(f317/'F259Mean.npz')
    local = arrays(f317/(name+'.npz'))
    raw_old = arrays(f317/(name+'-borrow.npz'))
    x,y = pairs(cases,name)
    reference,old = np.split(panel.values(src['source'],None),2)
    differences = panel.directions(reference)
    current = panel.values(local['Plain_wire'],None)
    seen,mapped = {},{}
    for method,n in SIZES.items():
        stem = name+'-'+method
        path = out/(stem+'.f32')
        matrix = saved(path,estimate(x[:n],y[:n],method),replay)
        raw[path.name] = digest(path)
        fields,delta = apply(matrix,differences,current,old)
        mapped[method] = previous.alignment(delta,local['delta'])
        for k in (*previous.METHODS,'Old'):
            fields[k] = read(model,fields[k+'_wire'],None)
        raw[stem+'.npz'] = store(out,stem,fields,replay)
        seen[method] = fields

    def matches(y,z):
        return (y==z).all(1).astype(float)

    def compare(y):
        return matches(y,test[panel.REVERSE])

    arms = {}
    for method,z in seen.items():
        good = compare(z['Direct'])
        recovered = matches(z['Old'],test)
        comparisons = dict(own=local['Direct'],untranslated=raw_old['Direct'],
                           Rotate=seen['Rotate']['Direct'],Inverse=z['Inverse'],
                           Unrelated=z['Unrelated'])
        contrasts = {k:scores.interval(good-compare(v)) for k,v in comparisons.items()}
        contrasts.update(read_untranslated=scores.interval(recovered-matches(raw_old['legacy'],test)),
                         read_Rotate=scores.interval(recovered-matches(seen['Rotate']['Old'],test)))
        legacy = scores.baseline(test,z['Old'])
        detailed = {k:scores.word_change(ref,test,z[k],local['Plain'],k) for k in previous.METHODS}
        ep,rp = screens(good.mean(),contrasts,legacy)
        arms[method] = dict(scores=detailed,legacy=legacy,alignment=mapped[method],
                            contrasts=contrasts,edit_pass=ep,read_pass=rp)
        print(name,method,good.mean(),recovered.mean(),legacy['tokens'],ep,rp)
    return arms


def main(mode,out,f257,f259,f296,f317):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,cases,ref,test = inputs(f257,f259,f296,f317)
    pre = mode=='preflight'
    if pre:
        out.mkdir(parents=True,exist_ok=True)
        controls()
    prepare(out,cfg,cases,ref,test,f259,f296,f317,pre)
    if pre:
        for name in READERS:
            x,y = pairs(cases,name)
            for method,n in SIZES.items():
                path = out/'check.f32'
                saved(path,estimate(x[:n],y[:n],method),False)
                path.unlink()
        checks = dict(prior=4,anchors=len(cases['ids']),known=4,prior_edits=2,
                      packets=5120,maps=10,decisions=4)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in checks.items()})
        return write(out/'setup.json',cfg)
    assert cfg=={k:v for k,v in load(out/'setup.json').items() if k!='observations'}
    replay = mode=='verify'
    raw,arms = {},{}
    for name in READERS:
        model,_ = previous.instance(name,f259,None,f296)
        arms[name] = evaluate(out,cases,name,model,f317,ref,test,replay,raw)
    passed = arms['Uniform']['Full']['edit_pass']
    result = dict(raw=raw,arms=arms,setup=digest(out/'setup.json'),
                  decision='success' if passed else 'negative')
    if replay:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
