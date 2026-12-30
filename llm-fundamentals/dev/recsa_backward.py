"""F433. Compare memory, speed and agreement of fused training through F423."""
from pathlib import Path
from unittest.mock import patch
import time
import sys
import numpy as np
import torch

import recsa_distance as base
import recsa_grad as grad
import recsa_gradient_checks as checks
from subword_common import HERE,load,digest,write,observations,vector

fit = base.fit
SPEC = HERE.parent/'tasks/00421-recsa-backward.json'
MODULES = base.MODULES + ['recsa_backward','recsa_grad','recsa_gradient_checks','test_recsa_backward','audit433']


def predict(model,ids,pools):
    return model.read(grad.trainable(model,ids,pools))


def judge(item,old):
    fidelity = (abs(item['wins']-old['wins'])<=.05*old['wins']
                and abs(item['bits']-old['bits'])<=.02
                and max(abs(x-y) for x,y in zip(item['validation'],old['validation'],strict=True))<=.05)
    speed = old['seconds']/item['seconds']
    fraction = item['peak']/old['peak']
    return dict(fidelity=fidelity,speed=speed,fraction=fraction,
                passed=fidelity and speed>=2 and fraction<=.7)


def decide(outcomes):
    a = [item['passed'] for item in outcomes]
    if not any(a):
        return 'negative'
    return 'success' if len(a)==2 and all(a) else 'inconclusive'


def warm(f258,pools,batch):
    model = fit.ev.load_reader(f258/'terminal.pt')
    old = {k:v.clone() for k,v in model.state_dict().items()}
    fixed = vector(pools)
    with patch.object(fit,'predict',predict):
        start = time.perf_counter()
        result = fit.update(model,fit.optimizer(model),batch,.00005,dict(pools=pools))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        assert torch.isfinite(result).all() and result[1]>0
        fit.verify_params(model,old,pools,fixed)
    return float(result[0]),elapsed


def main(mode,out,f257,cache,f228,f242,f258,f415,f423,f420):
    setup,panel,models = base.sources(SPEC,MODULES,f257,cache,f228,f242,f258,f415,f423,f420)
    pools = models['Learned'][1]
    del models
    old = load(f420/'verified.json')['Learned']
    log = f420/'Learned-train.npz'
    assert digest(log)==old['log']
    ix,batch,dev,lr = fit.data(f257)
    previous = np.load(log)
    for a,b in [(ix,previous['rows']),(lr,previous['rate'])]:
        np.testing.assert_array_equal(a,b)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        start = time.perf_counter()
        tests = checks.gradients(pools[0])
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        eager = float(fit.objective(fit.ev.load_reader(f258/'terminal.pt'),batch[0],dict(pools=pools)))
        initial,cold = warm(f258,pools,batch[0])
        print('losses',eager,initial,previous['steps'][0,0],cold)
        assert abs(initial-eager)<.001 and abs(previous['steps'][0,0]-eager)<1.e-6
        setup.update(errors=tests,cold_check=seconds,cold_batch=cold,first_nats=[eager,initial])
        setup['observations'] = observations(SPEC,dict(sources=(0,3),autograd=(0,8),causal=(0,2),
                                       update=(0,1),anchor=(0,1),criteria=(0,5)))
        write(out/'setup.json',setup)
        return
    verify = mode=='verify'
    assert verify or mode=='run'
    prev = load(out/'setup.json')
    assert all(prev[k]==v for k,v in setup.items()) and all(r['value']==0 for r in prev['observations'])
    results = []
    if not verify:
        initial,seconds = warm(f258,pools,batch[0])
        assert abs(initial-prev['first_nats'][0])<.001
        write(out/'warmup.json',dict(initial=initial,seconds=seconds))
    for i in range(2):
        path = out/f'pass{i}'
        model = fit.ev.load_reader(f258/'terminal.pt')
        if not verify:
            path.mkdir()
        with patch.object(fit,'predict',predict):
            if not verify:
                fit.run_arm(path,'Learned',model,pools,batch,dev,lr,ix)
            # fit.score computes validation via the patched fit.objective.
            # For both terminal evaluations ev.assess uses the original recsa_core.predict.
            raw,info = fit.score(path,'Learned',panel,model,pools,dev,verify)
        result = judge(info,old)
        print('pass',i,result,flush=True)
        results.append(dict(info,**result))
        if not result['fidelity']:
            break
    write(out/('verified.json' if verify else 'scores.json'),
          dict(setup=digest(out/'setup.json'),warmup=digest(out/'warmup.json'),
               runs=results,decision=decide(results)))
    print(decide(results))


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
