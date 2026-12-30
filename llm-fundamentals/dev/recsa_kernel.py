"""F423. Verify a fused recursive operator and time it through the final hidden layer."""
from pathlib import Path
import sys
import numpy as np
import torch
import triton
from torch.nn import functional as F

import recsa_pool as first
import recsa_walk as kernel
import recsa_bench as bench
from subword_common import HERE, digest, observations, load, write
import walk_checks
import test_recsa_kernel as tests

SPEC = HERE.parent/'tasks/00411-recsa-kernel.json'
MODULES = first.MODULES+['recsa_kernel','walk_checks','recsa_walk','recsa_bench',
                         'test_recsa_kernel','audit423']


@torch.no_grad()
def evaluate(model,pools,panel):
    _,x,q,tgt,_,rows = panel
    scores,losses = [],[]
    for i in range(0,len(x),4):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = kernel.hidden(model,x[i:i+4],pools)
            z = model.read(h[torch.arange(4,device='cuda'),q[i:i+4]])
        scores.append(z.double().log_softmax(-1).gather(-1,tgt[i:i+4])/np.log(2))
    for xy in rows.split(4):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y = model.read(kernel.hidden(model,xy[:,:-1],pools))
        ce = F.cross_entropy(y.flatten(0,1).double(),xy[:,1:].flatten(),reduction='none')
        losses.append(ce.view(len(xy),-1)/np.log(2))
    return dict(scores=torch.cat(scores).reshape(-1,2,2).cpu().numpy(),
                cost=torch.cat(losses).cpu().numpy())


def functional(raw,original):
    changed = int((first.ev.wins(raw)!=first.ev.wins(original)).sum())
    error = float((raw['cost']-original['cost']).mean())
    return dict(first.ev.summary(raw),changed=changed,delta=error,
                fidelity=changed<=5 and abs(error)<=.005)


def setup_run(out,f257,cache,f228,f242,f258,old):
    base,panel,model = first.inputs(SPEC,MODULES,f257,cache,f228,f242,f258)
    ref = load(old/'verified.json')
    assert ref==load(old/'scores.json') and ref['setup']==digest(old/'setup.json')
    earlier = load(old/'setup.json')
    assert all(base['code'][k]==v for k,v in earlier['code'].items())
    assert base['device_id']==earlier['device_id']
    base.update(f415=digest(old/'verified.json'),triton=triton.__version__)
    assert ref['Learned']['raw']==digest(old/'Learned.npz')
    assert ref['stages'][1]==digest(old/'phase2.pt')
    pools = first.fit.fresh().requires_grad_(False)
    pools.load_state_dict(torch.load(old/'phase2.pt',weights_only=True))
    return base,panel,model,pools


def main(mode,out,f257,cache,f228,f242,f258,old):
    out.mkdir(parents=True,exist_ok=True)
    base,panel,model,pools = setup_run(out,f257,cache,f228,f242,f258,old)
    if mode=='preflight':
        tests.outcomes()
        tests.timer()
        trace = walk_checks.paths(model,pools,panel[-1][:1,:-1])
        print('trace',trace)
        write(out/'trace.json',trace)
        base.update(trace=digest(out/'trace.json'),observations=observations(SPEC,dict(
            checkpoints=(0,2),short=(0,2),causal=(0,2),trace=(0,6),paths=(0,9),
            timer=(0,3),boundary=(0,6))))
        write(out/'setup.json',base)
        return
    replay = mode=='verify'
    assert replay or mode=='run'
    setup = load(out/'setup.json')
    base.update(trace=digest(out/'trace.json'),observations=setup['observations'])
    assert setup==base and all(v['value']==0 for v in base['observations'])
    raw = evaluate(model,pools,panel)
    r = functional(raw,dict(np.load(old/'Learned.npz')))
    print('fidelity',r)
    if not replay:
        np.savez(out/'fused.npz',**raw)
        write(out/'outcome.json',r)
    else:
        assert r==load(out/'outcome.json')
        for name,data in raw.items():
            np.testing.assert_array_equal(data,np.load(out/'fused.npz')[name])
    if r['fidelity']:
        trial = bench.suite(model,pools,f257,replay)
        write(out/f'timing{int(replay)}.json',trial)
    # Both timing passes are required for the verdict. Run the first
    # independent recount after the second process has finished measuring.
    if replay:
        tables = [bench.summarize(load(out/f'timing{i}.json')) for i in range(2)] if r['fidelity'] else []
        results = bench.verdict(True,*tables) if tables else ('negative','negative')
        scores = dict(r,setup=digest(out/'setup.json'),raw=digest(out/'fused.npz'),
                      counts={str(n):bench.counts(n) for n in bench.LENGTHS},timing=tables,
                      decision=results[0],crossover=results[1])
        write(out/'scores.json',scores)
        print('speed and crossover',results)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
