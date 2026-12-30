"""F355. Frozen readout-state lookup against the F349 datastore and trials."""
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch

import hidden_lookup as lookup
import hidden_probe as probe
import test_subword_hidden as tests
import subword_votes as previous
import vote_probe
from subword_common import HERE,bind,digest,load,observations,stream,write
from subword_countwords import store

SPEC=HERE.parent/'tasks/00343-subword-hidden.json'
MODULES=sorted(set(previous.MODULES)|{'hidden_lookup','hidden_probe','test_subword_hidden',
                                      'subword_hidden','audit355'})
F349='8a4bb3e32e3f7fc3ba84b5739e22157b7b47380e270d32a912f58dc84ba16aa1'
EQ=np.testing.assert_array_equal


def inputs(root,pilot):
    p={n:root/f'exp_{n:05d}'/('001_'+previous.INPUTS[n][0]) for n in (257,258,342)}
    src=p[349]=root/'exp_00349/001_votes'
    cfg=bind(p[257],SPEC,MODULES)
    assert '4090' in cfg['device']
    prior=load(src/'setup.json')
    for n,folder in p.items():
        h=F349 if n==349 else previous.INPUTS[n][1]
        assert digest(folder/'verified.json')==h
        assert n==349 or prior['f'+str(n)]==h
        cfg['f'+str(n)]=h
        result=load(folder/'verified.json')
        assert result==load(folder/'scores.json')
        meta=(result['training'] if n==258 else result)
        assert meta['setup']==digest(folder/'setup.json')
        if n==258:
            assert digest(folder/'terminal.pt')==meta['weights']
    for name,h in prior['code'].items():
        assert cfg['code'][name]==h
    result=load(src/'verified.json')
    assert result['decision']=='negative'
    for name,h in [('pilot',prior['pilot']),('store',prior['bank']),('report',result['raw'])]:
        assert digest(src/(name+'.npz'))==h
    case='pilot' if pilot else 'report'
    original=dict(np.load(src/(case+'.npz')))
    panelmeta=load(p[342]/'source.json')
    assert digest(p[342]/'source.json')==load(p[342]/'setup.json')['source']
    assert digest(p[342]/'panel.npz')==panelmeta['panel']
    assert digest(p[342]/'rows.json')==panelmeta['rows']
    info=dict(np.load(p[342]/'panel.npz'))
    _,trial,windows=previous.resume_panel.split(info,pilot)
    EQ(original['quartets'],trial//4)
    EQ(previous.lookup.observed(windows),original['observed'])
    EQ(windows[:,160:192:8].ravel(),original['targets'])
    records=stream(p[257],'report')[:98304*16+1].copy()
    values=records[16::16].copy()
    bank=records[:-1].reshape(98304,16)
    EQ(values,np.load(src/'store.npz')['values'])
    EQ(bank[1:,0],values[:-1])
    if pilot:
        previous.distinct(p,bank,values,info)
    # Check the stored continuous votes and permuted values against the original identities.
    labels=np.stack((values,np.random.default_rng(3491).permutation(values)))
    replay=(labels[:,original['Float']]==original['targets'][None,:,None]).mean(2).T
    EQ(replay,original['votes_Float'])
    recomputed=previous.lookup.literal(original['observed'],bank)
    EQ(recomputed['Literal'],original['Literal'])
    EQ(recomputed['order'],original['order'])
    for k,arr in previous.lookup.votes(original,values,original['targets']).items():
        EQ(arr,original[k])
    reader=original['cost'][:,::8].ravel()
    if pilot:
        assert vote_probe.pilot(reader,original)==prior['choices']
    else:
        for name in ('Float','Literal'):
            ctrl=vote_probe.cost(reader,original['votes_'+name][:,0],.01)
            assert abs(ctrl.mean()-result['fixed']['arms'][name]['bits'])<1e-12
    return cfg,p,bank,values,windows,reader,original


def state_check(lm,windows,original,query):
    # Match the batch shape used for the unperturbed projections.
    words=original['observed']
    lookup.output_check(lm,words,query)
    changed=windows.copy()
    changed[:,161:]=(changed[:,161:]+1)%10000
    q=lookup.hidden(lm,previous.lookup.observed(changed))
    EQ(q[::4],query[::4])
    assert not np.array_equal(q[1::4],query[1::4])
    y=previous.reader.story(lm,changed[:,64:160],changed[:,160:])
    for k,v in y.items():
        EQ(v[:,0],original[k][:,0])
    assert not np.array_equal(y['cost'][:,1:],original['cost'][:,1:])


def qualify(encoded,bank,values):
    _,first=np.unique(bank,axis=0,return_index=True)
    ids=np.sort(first)[:32]
    hit,sim=lookup.scan(encoded[ids],encoded)
    EQ(hit[:,0],ids)
    np.testing.assert_allclose(sim[:,0],1,atol=1e-12,rtol=0)
    for beta in (0,20,80):
        selected=values[hit[:,:10]]
        clean=lookup.count(sim[:,:10],selected,values[ids],beta)
        selected[:,0]=(selected[:,0]+1)%10000
        bad=lookup.count(sim[:,:10],selected,values[ids],beta)
        assert (clean-bad>=.1-1e-12).all()
    for fn in (tests.ordering,tests.mass,tests.choose,tests.rejection,tests.screen):
        fn()
    checks=dict(archives=4,records=98304,stories=8704,reader=512,output=256,
                causal=512,self=32,pilot=2048,checks=5)
    return observations(SPEC,{k:(0,v) for k,v in checks.items()})


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(exist_ok=True,parents=True)
    pre=mode=='preflight'
    replay=mode=='verify'
    cfg,p,bank,values,windows,reader,original=inputs(root,pre)
    lm=previous.features.reader.reader('Dense',p[258],None,None).requires_grad_(False)
    cfg['frozen']=previous.reader.old.frozen((lm,))[0]
    assert cfg['frozen']==load(p[349]/'setup.json')['frozen'][0]
    if not pre:
        saved=load(out/'setup.json')
        assert cfg=={k:v for k,v in saved.items() if k not in ('choices','bank','pilot','observations')}
        assert digest(out/'pilot.npz')==saved['pilot'] and digest(out/'bank.npz')==saved['bank']
        assert all(i['value']==0 for i in saved['observations'])
    start=time.monotonic()
    forecast=previous.reader.story(lm,windows[:,64:160],windows[:,160:])
    for k,v in forecast.items():
        EQ(v,original[k],strict=True)
    keys=lookup.hidden(lm,original['observed'])
    if pre:
        state_check(lm,windows,original,keys)
    encoded=lookup.hidden(lm,bank)
    assert cfg['frozen']==previous.reader.old.frozen((lm,))[0]
    stats=dict(peak_cuda=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    del lm
    torch.cuda.empty_cache()
    print('Reader costs and predictions match F349',stats,flush=True)
    if pre:
        cfg['observations']=qualify(encoded,bank,values)
    start=time.monotonic()
    ids,scores=lookup.scan(keys,encoded)
    stats['search']=time.monotonic()-start
    print('Exact search seconds',stats['search'],flush=True)
    mass=lookup.votes(ids,scores,values,original['targets'])
    fields=dict(keys=keys,ids=ids,scores=scores,votes=mass)
    if pre:
        cfg['choices']=probe.pilot(reader,mass)
        cfg['bank']=store(out,'bank',dict(keys=encoded),False)[0]
        cfg['pilot']=store(out,'pilot',fields,False)[0]
        print('Choices',cfg['choices']['Hidden10'],cfg['choices']['Tuned'])
        return write(out/'setup.json',cfg)
    assert store(out,'bank',dict(keys=encoded),True)[0]==saved['bank']
    result=dict(setup=digest(out/'setup.json'),raw=store(out,'report',fields,replay)[0],
                **probe.test(reader,mass,saved['choices'],original,ids))
    stats['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if replay:
        assert result==load(out/'scores.json')
    write(out/('replay-time.json' if replay else 'time.json'),stats)
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(result['decision'],result['selected']['Tuned'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
