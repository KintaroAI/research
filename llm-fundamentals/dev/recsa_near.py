"""F450. Compare recent candidates and remote ones before looking up the answer."""
import sys
from pathlib import Path
import torch
import numpy as np
import recsa_accept as mixes
import recsa_index as earlier
import recsa_relevance as gate
from recsa_locate import locator,CASES,ev,contrast,dist
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00438-recsa-near.json'
MODULES = list(dict.fromkeys(mixes.MODULES+earlier.MODULES+
                                    ['recsa_near','recsa_relevance','test_recsa_near','audit450']))


def scores(model,v,q,ends):
    k,z = locator.embed(model,v,0)[0],locator.embed(model,q,1)[0]
    ix = torch.as_tensor(np.repeat(np.arange(len(q)),np.diff(ends)),device='cuda')
    return (k*z[ix]).sum(1).cpu().numpy()


def summary(views,near,cue,ends,pick,label):
    w = {k:ev.wins(dict(scores=v)) for k,v in views.items()}
    ref = w['Copy' if label.startswith('Lead') else 'WrongEqual']
    line = dict(wins={k:int(v.sum()) for k,v in w.items()},
                exact_near=sum(int(y in near[a:b]) for y,a,b in zip(cue,ends[:-1],ends[1:],strict=True)),
                chosen=int(pick.sum()),empty=int((np.diff(ends)==0).sum()),count=len(near),
                delta={k:contrast(w[k],ref) for k in ['Local','Relative']})
    return w,line


def main(mode,out,*args):
    setup,_,_ = dist.sources(SPEC,MODULES,*args[:-5])
    f431,_,f441,f445,f448 = args[-5:]
    for name,folder in [('f431',f431),('f441',f441),('f445',f445),('f448',f448)]:
        record = load(folder/'verified.json')
        prev = load(folder/'setup.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        setup[name] = digest(folder/'verified.json')
        if name!='f431':
            assert record['raw']==digest(folder/'outputs.npz')
        if name=='f441':
            assert prev['pairs']==digest(f441/'pairs.npz')
            assert record['training']['weights'][-1]==digest(f441/'lookup-8192.pt')
    assert prev['f441']==setup['f441'] and prev['f445']==setup['f445']
    pilot = mode=='preflight'
    out.mkdir(exist_ok=True,parents=True)
    if not pilot:
        adm = load(out/'setup.json')
        assert all(adm[k]==v for k,v in setup.items()) and all(o['value']==0 for o in adm['observations'])
    lex = dict(np.load(f441/'pairs.npz'))
    lookup,history,base = [dict(np.load(f/'outputs.npz')) for f in (f441,f445,f448)]
    model = earlier.embed(f441)
    raw,report,tables = {},{},{}
    for label in CASES:
        p = label+'_'
        remote,query,rank,q = [lookup[p+k] for k in ['views','query','Learned_index','q']]
        s = scores(model,remote,query,lookup[p+'borders'])
        np.testing.assert_array_equal(s,lookup[p+'Learned_rank'])
        np.testing.assert_array_equal(locator.choose(dict(Learned=s),lookup[p+'borders'])['Learned'],rank)
        x = history[p+'source']
        positions,keys,ends = gate.panel(x,q,lex,pilot)
        suffix = x[np.arange(len(x))[:,None],0,q[:,None]+np.arange(-31,1)]
        np.testing.assert_array_equal(np.where(lex['labels'][suffix],10000,suffix),query)
        near = scores(model,keys,query,ends)
        assert np.isfinite(near).all()
        if pilot:
            continue
        forecasts = {k:base[p+k+'_scores'] for k in ('Recent','Copy','Equal','WrongEqual')}
        extra,pick = gate.choose(s[rank[:,0]],near,ends,forecasts)
        views = dict(forecasts,**extra)
        tables[label],report[label] = summary(views,positions,lookup[p+'cue'],ends,pick,label)
        print(label,report[label],flush=True)
        raw.update({p+k:v for k,v in dict(positions=positions,ends=ends,near=near,pick=pick,**extra).items()})
    if pilot:
        gate.examples()
        setup['observations'] = observations(SPEC,dict(archives=(0,4),masking=(0,512),rank=(0,4),
                                           suffix=(0,4),gate=(0,3),scoring=(0,3)))
        write(out/'setup.json',setup)
        print('F441 ranking, near/far isolation and scoring checks passed.')
        return
    for size in ['4096','16384']:
        both = {k:v+tables['Gap'+size][k] for k,v in tables['Lead'+size].items()}
        report['combined'+size] = {k:{c:contrast(both[k],both[c]) for c in ['Shift','Equal']}
                                   for k in ['Local','Relative']}
    path = out/'outputs.npz'
    if mode=='verify':
        stored = dict(np.load(path))
        assert raw.keys()==stored.keys()
        for k in raw:
            np.testing.assert_array_equal(raw[k],stored[k])
    else:
        assert mode=='run'
        np.savez(path,**raw)
    decision = gate.verdict(report)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(
        report,setup=digest(out/'setup.json'),raw=digest(path),decision=decision))
    print(decision)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
