"""F415. Stage one of a small RecSA conversion, frozen TinyStories reader."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

import recsa_eval as ev
import recsa_fit as fit
from recsa_core import predict
from subword_common import HERE, bind, digest, load, write, observations, vector
from test_recsa_pool import controls

SPEC = HERE.parent/'tasks/00403-recsa-pool.json'
F258 = '01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'
MODULES = ['story_corpus','subword_pairs','recsa_core','recsa_fit','recsa_eval',
           'recsa_pool','test_recsa_pool','audit415']


def inputs(spec, modules, f257, cache, f228, f242, f258):
    prior = load(f258/'verified.json')
    assert digest(f258/'verified.json')==F258 and load(f258/'scores.json')==prior
    assert prior['raw']==digest(f258/'predictions.npz')
    assert prior['training']['weights']==digest(f258/'terminal.pt')
    assert prior['training']['setup']==digest(f258/'setup.json')
    setup = bind(f257,spec,modules)
    setup.update(f258=F258,device_id=str(torch.cuda.get_device_properties(0).uuid))
    previous = load(f258/'setup.json')
    assert setup['f257']==previous['f257']
    for k in ['story_corpus','subword_pairs','subword_model']:
        assert setup['code'][k]==previous['code'][k]
    panel = ev.panel(f257,cache,f228,f242)
    assert digest(f258/'rows.json')==prior['rows'] and panel[0]==load(f258/'rows.json')
    model = ev.load_reader(f258/'terminal.pt')
    return setup, panel, model


def decision_checks():
    dense = dict(wins=370,bits=2.)
    learned = dict(wins=340,bits=2.01,bands=[100,90,150])
    a,b,c = (.02,.01,.03), (0.,-.003,.003), (.01,-.001,.02)
    assert ev.judge(dense,learned,(a,b))==(True,'success')
    assert ev.judge(dense,learned,(b,c))==(True,'inconclusive')
    assert ev.judge(dense,learned,(b,b))==(True,'negative')
    assert ev.judge(dense,dict(learned,bits=2.021),(b,a))==(False,'success')
    assert not ev.judge(dense,dict(learned,bands=[79,100,161]),(b,b))[0]
    assert not ev.judge(dense,dict(learned,wins=332),(b,b))[0]


def check_dense(model,panel,f258):
    ref = np.load(f258/'predictions.npz')
    now = ev.assess(model,panel)
    print('dense',ev.summary(now))
    assert np.abs(np.subtract(ev.bands(now),[118,93,160])).max()<=2
    assert abs(ref['cost'][:64].mean()-now['cost'].mean())<=.005
    return now


def qualify(model,panel,f258):
    decision_checks()
    data = controls('cuda')
    check_dense(model,panel,f258)
    rows = panel[-1][:2,:-1]
    fit.gradient_check(model,rows)
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        pool = fit.fresh()
        damaged = rows.clone()
        damaged[:,781:] = (damaged[:,781:]+183)%10000
        sel = (slice(None),torch.tensor([0,63,64,515,780],device='cuda'))
        a = predict(model,rows,pool,select=sel)
        b = predict(model,damaged,pool,select=sel)
        assert torch.equal(a,b)
    data.update(files=(0,2),groups=(0,len(panel[0])),dense=(0,4),
                gradients=(0,2),decisions=(0,6))
    return data


@torch.no_grad()
def teacher_kl(model,pools,panel):
    times = torch.arange(70,1024,23,device='cuda')
    return [float(v) for v in fit.loss(model,pools,panel[-1][:16,:-1],times,k=8)]


def main(mode,out,f257,cache,f228,f242,f258):
    out.mkdir(parents=True,exist_ok=True)
    setup,panel,model = inputs(SPEC,MODULES,f257,cache,f228,f242,f258)
    if mode=='preflight':
        data = qualify(model,panel,f258)
        setup['observations'] = observations(SPEC,data)
        write(out/'setup.json',setup)
        print(setup['observations'])
        return
    saved = load(out/'setup.json')
    setup['observations'] = saved['observations']
    assert saved==setup and all(m['value']==0 for m in setup['observations'])
    verify = mode=='verify'
    assert verify or mode=='run'
    if verify:
        pools = fit.fresh().requires_grad_(False)
        pools.load_state_dict(torch.load(out/'phase2.pt',weights_only=True))
    else:
        assert not (out/'phase1.pt').exists()
        pools = fit.train(model,f257,out)
    params = vector(pools).numel()
    scores = dict(setup=digest(out/'setup.json'),pool_parameters=params,
                  training=digest(out/'training.npz'),
                  stages=[digest(out/f'phase{p}.pt') for p in (1,2)])
    results = {}
    for label,options in [('Dense',None),('Latest',dict(latest=True)),('Mean',{}),
                          ('Learned',dict(pools=pools))]:
        t = time.perf_counter()
        print(label,flush=True)
        result = ev.assess(model,panel,options)
        if label in ('Mean','Learned'):
            src = [None]*4 if label=='Mean' else pools
            result['kl'] = np.array(teacher_kl(model,src,panel))
        file = out/(label+'.npz')
        if verify:
            archive = np.load(file)
            assert set(archive)==set(result)
            for k in result:
                np.testing.assert_allclose(archive[k],result[k],rtol=0,atol=1e-6)
            result = dict(archive)
        else:
            np.savez(file,**result)
        results[label] = result
        info = ev.summary(result)
        if 'kl' in result:
            info['kl'] = result['kl'].tolist()
        print(info, 'seconds',round(time.perf_counter()-t,3))
        scores[label] = dict(info,raw=digest(file))
    for other in ('Dense','Latest','Mean'):
        scores['vs'+other] = ev.compare(results['Learned'],results[other])
    good,effect = ev.judge(scores['Dense'],scores['Learned'],scores['vsMean'])
    scores.update(substitute=good,distillation=effect,
                  decision=effect if good else 'negative')
    write(out/('verified.json' if verify else 'scores.json'),scores)
    print(scores['decision'],effect,scores['vsMean'])


if __name__=='__main__':
    main(sys.argv[1], *map(Path,sys.argv[2:]))
