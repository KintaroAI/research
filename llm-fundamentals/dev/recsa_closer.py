"""F515. Paired comparison of two virtual ages with identical learned addresses."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_relocate as previous
from recsa_deliver import CASES,ARMS
from relocate_results import wins,interval,gate,summarize
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00503-recsa-closer.json'
eq = np.testing.assert_array_equal
SHIFTED = [m for m in ARMS if m!='GroupOld']


def sources(args):
    cfg,model,data,a = previous.sources(*args[:-2])
    for n,p in zip((511,512),args[-2:],strict=True):
        prior = load(p/'verified.json')
        assert prior==load(p/'scores.json') and prior['setup']==digest(p/'setup.json')
        assert prior['raw']==digest(p/'outputs.npz')
        cfg['f'+str(n)] = digest(p/'verified.json')
    baseline = previous.baseline(model,data,a,args[-3])
    old = load(args[-1]/'setup.json')
    assert all(cfg[k]==old[k] for k in cfg if k not in ('f511','f512'))
    assert old['baseline']==baseline
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg.update(parent=cfg['spec_sha256'],spec_sha256=digest(SPEC),baseline=baseline)
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in ('recsa_closer','audit515','test_recsa_closer')})
    prev = dict(np.load(args[-1]/'outputs.npz'))
    for k,v in a.items():
        eq(prev[k],v,strict=True)
    return cfg,model,a,prev


def replay(model,a,prev):
    for case in CASES:
        for k in ('GroupOld','Group'):
            previous.measure(model,a,case,k)
            for v in ('_scores','_first','_weights'):
                eq(a[case+k+v],prev[case+k+v],strict=True)


def shift(a):
    for c in CASES:
        for k in SHIFTED:
            a[c+k+'_address'][:,1] = a[c+'_q']-128


def report(a,prev,f511):
    result = summarize(a)
    for c in CASES:
        for k in SHIFTED:
            current = wins(a[c+k+'_scores'])
            other = wins(prev[c+k+'_scores'])
            result[c][k].update(over256=interval(current-other),held256=int(sum(current*other)))
    intact = result['Lead']['Group']['same']*10>=9*result['Lead']['Age4']['wins']
    result['age'] = gate([result['Gap']['Group']['over256']],intact,1)
    # Used only as a post-scoring diagnostic.
    with np.load(f511/'outputs.npz') as ref:
        for key in ('q','cue'):
            eq(a['Gap_'+key],ref['original_'+key])
        for key in ('tgt','chosen'):
            eq(a[key],ref['original_'+key])
        for k in SHIFTED:
            tag = 'Gap'+k
            hit = a[tag+'_address'][:,0]==ref['original_True_source']
            assert hit.sum()==result['Gap'][k]['hits']
            drift = np.max(abs(a[tag+'_scores'][hit]-ref['original_True128_scores'][hit]))
            changes = (a[tag+'_first'][hit]!=ref['original_True128_first'][hit]).sum()
            result['Gap'][k].update(oracle_bits=float(drift),oracle_changes=int(changes))
    return result


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    cfg,model,a,prev = sources(args)
    initial = vector(model)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode!='run':
        replay(model,a,prev)
    else:
        for c in CASES:
            for field in ('_scores','_first','_weights'):
                key = c+'GroupOld'+field
                a[key] = prev[key]
    shift(a)
    if mode=='preflight':
        from test_recsa_closer import qualify
        qualify(model,a,prev)
        assert torch.equal(initial,vector(model))
        cfg['observations'] = observations(SPEC,dict(archives=(0,9),placements=(0,256),replay=(0,768),
                                                   causal=(0,2),verdict=(0,4)))
        write(path,cfg)
        print('Replayed all reference answers, true positions and age 256. Causal checks passed.')
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and not any(x['value'] for x in setup['observations'])
    for c in CASES:
        for m in SHIFTED:
            previous.measure(model,a,c,m)
            assert torch.equal(initial,vector(model))
    path_out = out/'outputs.npz'
    if mode=='run':
        with path_out.open('xb') as handle:
            np.savez(handle,**a)
    else:
        with np.load(path_out) as ref:
            assert set(a)==set(ref.files)
            for k,v in a.items():
                eq(v,ref[k],strict=True)
    summary = report(a,prev,args[-2])
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(**summary,setup=digest(path),raw=digest(path_out)))
    print(summary['primary'],summary['grouping'],summary['age'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
