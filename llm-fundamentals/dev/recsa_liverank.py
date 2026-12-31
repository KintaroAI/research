"""F557. Keep the Found decision and measure two ways to provide its half keys."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_fastpost_index as index
import recsa_liverank_data as data
import recsa_liverank_select as route
import recsa_liverank_timing as timing
import recsa_sharedprice_read as reader
import recsa_stream_read as read
from recsa_sharedprice import causal
from recsa_utility import save
from subword_common import digest,fingerprint,load,observations,write

eq=np.testing.assert_array_equal


def check_bank(lib,models,ranker,bank,pilot):
    writer=models[1]
    letters=writer.letters.cpu().numpy()
    x,k=bank['x'],bank['key']
    ix=bank['sample'][:32] if pilot else slice(None)
    q,y=bank['q'][ix],bank['y'][ix]
    cache=route.halves(writer,x)
    eq(k,read.combine(cache[1],cache[0]))
    store=index.build(lib,x,letters,len(x))
    ref=bank['anchor']
    lexical=store.query(q)
    index.check(lexical,{k:a[ix] for k,a in ref['lexical'].items()})
    ids=lexical['pool'][:,:16]
    v=read.encode(writer,q)
    eq(v,bank['v'][ix])
    eq(ids,ref['ids'][ix])
    sizes={}
    raw={'ids':ids,'v':v}
    cached=None
    inputs={}
    for mode in route.MODES:
        held=cache if mode=='Cached' else None
        sizes[mode]=route.account(store,x,k,held)
        selected=route.select(mode,x,q,k,v,ids,writer,ranker,held)
        route.check(mode,selected,ref,ix)
        raw[mode]=selected['choice']
        if mode=='Exact':
            raw['cosine']=selected['sim']
        elif mode=='Cached':
            cached=selected
        elif mode=='Recomputed':
            assert cached is not None
            for field,a in selected.items():
                eq(a,cached[field],strict=True)
            raw.update(features=selected['features'],scores=selected['scores'])
            if pilot:
                broken=route.compare(np.roll(x,1,axis=0),q,k,v,ids,writer,ranker,cache)
                eq(selected['features'][:,:,:4],broken['features'][:,:,:4])
                assert np.any(selected['features'][:,:,4:]!=broken['features'][:,:,4:])
                assert not np.array_equal(route.best(ids,broken['scores']),selected['choice'])
        inputs[mode]=(selected['records'],selected['cos'])
    # Forecast each path in full. The timed runs independently recompute retrieval and selection.
    costs={}
    deviations={}
    for (mode,r),name in zip(timing.ARMS,timing.KEYS,strict=True):
        records,sim=inputs.get(mode,(None,None))
        trace=reader.run(models,r,q,y,records,sim,count=True)
        if pilot and mode=='Recomputed':
            causal(models,r,trace,q,y,records,sim)
            changed=y.copy()
            changed[:,1:]=(changed[:,1:]+123)%10000
            eq(reader.run(models,r,q,changed,records,sim)['cost'][:,0],trace['cost'][:,0])
        a=costs[name]=trace['cost']
        target='Recent' if r=='Recent' else route.archive_mode(mode)+'-'+r
        reference=ref['cost'][target][ix]
        np.testing.assert_allclose(a,reference,rtol=0,atol=2.e-11)
        deviations[name]=float(np.max(np.abs(a-reference)))
        if mode=='Recomputed':
            eq(a,costs['Cached-'+r])
    return dict(**raw,**costs),dict(size=sizes,deviation=deviations), (store,cache,costs)


def qualify(cfg,lib,models,ranker,panels):
    from test_recsa_liverank import test_boundary
    test_boundary()
    cfg['proof']={}
    for key,banks in panels.items():
        for b,bank in enumerate(banks):
            raw,details,_=check_bank(lib,models,ranker,bank,True)
            cfg['proof'][key+str(b)]=dict(outputs={k:fingerprint(v) for k,v in raw.items()},**details)
            print('Matched candidate features, selections, costs and damaged controls',key,b,flush=True)
    cfg['observations']=observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),panels=(0,4),
        exact=(0,128),rank=(0,128),reads=(0,128),damage=(0,4),timing=(0,4)))


def study(out,lib,models,ranker,panels,verify):
    log=out/'timings.json'
    raw,stores,details={},{},{}
    for key,banks in panels.items():
        for b,bank in enumerate(banks):
            tag=key+str(b)
            block,details[tag],stores[key,b]=check_bank(lib,models,ranker,bank,False)
            raw[tag]=save(out/(tag+'.npz'),block,verify)
            print('All 3072 prompts matched',tag,flush=True)
    storage={k:v['size'] for k,v in details.items()}
    if not verify:
        write(log,timing.measure(panels,stores,models,ranker))
    results=timing.summary(load(log))
    return dict(raw=raw,details=details,work=route.budgets(),results=results,time_sha=digest(log),
                **timing.verdict(results,storage))


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cfg,models,ranker,panels=data.setup(root)
    lib,cfg['compiled']=index.compile_module()
    out.mkdir(parents=True,exist_ok=True)
    f=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,lib,models,ranker,panels)
        assert data.frozen(models,ranker)==cfg['frozen']
        write(f,cfg)
        return
    approved=load(f)
    assert all(approved[k]==v for k,v in cfg.items()) and all(a['value']==0 for a in approved['observations'])
    verify=mode=='verify'
    result=study(out,lib,models,ranker,panels,verify)
    result.update(setup=digest(f))
    assert data.frozen(models,ranker)==cfg['frozen']
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F557',result['decision'],result['speed'],result['space'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
