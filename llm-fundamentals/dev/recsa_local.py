"""F427. Test accuracy versus ordinary text with some branches reserved."""
from pathlib import Path
import sys

import numpy as np
import torch
import recsa_adapt as fit
import recsa_select as select
from subword_common import HERE, digest, load, write, observations, vector

SPEC = HERE.parent/'tasks/00415-recsa-local.json'
MODULES = fit.MODULES + ['recsa_local','recsa_select','test_recsa_local','audit427']
ev = fit.ev


def decision(stats,baseline,search,early):
    win = stats['wins']>=.95*baseline['wins']
    floors = all(w>=floor for w,floor in zip(stats['bands'],(80,80,128)))
    if not win or not floors or search[0]<.02 or early[0]<=0:
        return 'negative'
    return 'success' if min(search[1],early[1])>0 else 'inconclusive'


def describe(a,search):
    delta = search['cost']-a['cost']
    gain = delta.reshape(-1,8).mean(0)
    return dict(offset=gain.tolist(),first=float(gain[:2].mean()),last=float(gain[-2:].mean()),
                long=float(delta[:,255:].mean()))


def baseline_model(f258,f420,name):
    path = f258/'terminal.pt' if name=='Frozen' else fit.savepoint(f420,name,800)
    return ev.load_reader(path)


def controls(panel,pools,f258,f415,f420,rows):
    from test_recsa_local import boundaries
    boundaries()
    select.check('cuda')
    idx,sample = fit.subset(panel)
    for name in ('Dense','Frozen','Learned'):
        model = baseline_model(f258,f420,name)
        with select.routing('Search'):
            score = ev.assess(model,sample,None if name=='Dense' else dict(pools=pools))
        ref = np.load(f415/'Learned.npz' if name=='Frozen' else f420/f'{name}.npz')
        np.testing.assert_allclose(ref['scores'][idx],score['scores'],atol=1e-6,rtol=0)
        np.testing.assert_allclose(ref['cost'][:4],score['cost'],atol=1e-6,rtol=0)
        if name!='Dense':
            np.testing.assert_array_equal(ref['hits'][idx],score['hits'])
            np.testing.assert_array_equal(ref['counts'],score['counts'])
    fixed = vector(pools)
    for name in select.NEW:
        with select.routing(name):
            model = baseline_model(f258,f420,'Frozen')
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                x = rows[:,:-1]
                changed = x.clone()
                changed[:,713:] = (changed[:,713:]+371)%10000
                pos = (slice(None),torch.tensor([15,64,311,512,712],device='cuda'))
                assert torch.equal(*(fit.predict(model,v,pools,select=pos) for v in (x,changed)))
            # Select a fully summarized, non-current group for this rule.
            with torch.enable_grad():
                q,k,v = torch.randn(3,1,1,256,64,device='cuda')
                k.requires_grad_(True)
                v.requires_grad_(True)
                traces = []
                out = fit.sparse(q,k,v,model.rot,pools[0],traces=traces)
                level,ids,_,kept = traces[-1][0]
                assert level==1
                address = int(ids[0,0,-1][kept[0,0,-1]][0])*8
                out[0,0,-1,0].backward()
                for item in (k,v):
                    assert (item.grad[0,0,address:address+8].norm(dim=-1)>0).all()
            original = {k:v.clone() for k,v in model.state_dict().items()}
            result = fit.update(model,fit.optimizer(model),rows,.00005,dict(pools=pools))
            fit.verify_params(model,original,pools,fixed)
            print('disposable',name,result.tolist())
    return dict(sources=(0,2),batches=(0,800),select=(0,4),coverage=(0,4),
                causal=(0,3),reference=(0,3),gradients=(0,3),verdict=(0,6))


def main(mode,out,f257,cache,f228,f242,f258,f415,f420):
    out.mkdir(parents=True,exist_ok=True)
    setup,panel,_ = fit.first.inputs(SPEC,MODULES,f257,cache,f228,f242,f258)
    rec = load(f420/'verified.json')
    assert rec==load(f420/'scores.json') and rec['setup']==digest(f420/'setup.json')
    old = load(f420/'setup.json')
    assert all(setup['code'][k]==v for k,v in old['code'].items())
    assert old['f415']==digest(f415/'verified.json') and setup['device_id']==old['device_id']
    setup.update(f420=digest(f420/'verified.json'),f415=old['f415'])
    weights = f415/'phase2.pt'
    source = load(f415/'verified.json')
    assert source['stages'][1]==digest(weights) and source['Learned']['raw']==digest(f415/'Learned.npz')
    pools = fit.first.fit.fresh().requires_grad_(False)
    pools.load_state_dict(torch.load(weights,weights_only=True))
    ix,batch,dev,rate = fit.data(f257)
    raw,stats = {},{}
    for label,arm in [('Dense','Dense'),('Search','Learned')]:
        assert digest(fit.savepoint(f420,arm,800))==rec[arm]['checkpoints'][-1]
        log = f420/f'{arm}-train.npz'
        assert digest(log)==rec[arm]['log'] and digest(f420/f'{arm}.npz')==rec[arm]['raw']
        for field,x in [('rows',ix),('rate',rate)]:
            np.testing.assert_array_equal(np.load(log)[field],x)
        raw[label],stats[label] = dict(np.load(f420/f'{arm}.npz')),rec[arm]
    if mode=='preflight':
        info = controls(panel,pools,f258,f415,f420,batch[0])
        setup['observations'] = observations(SPEC,info)
        write(out/'setup.json',setup)
        return
    verify = mode=='verify'
    assert verify or mode=='run'
    old = load(out/'setup.json')
    setup['observations'] = old['observations']
    assert setup==old and all(not m['value'] for m in old['observations'])
    for name in select.NEW:
        print(name,flush=True)
        folder = out/name
        model = ev.load_reader(f258/'terminal.pt')
        with select.routing(name):
            if not verify:
                folder.mkdir()
                fit.run_arm(folder,'Learned',model,pools,batch,dev,rate,ix)
            raw[name],stats[name] = fit.score(folder,'Learned',panel,model,pools,dev,verify)
        np.testing.assert_array_equal(raw[name]['counts'],raw['Search']['counts'])
    for name in select.NEW:
        current = stats[name]
        current['gain'] = describe(raw[name],raw['Search'])
        for ref in ('Search','Dense','Early4'):
            current['vs'+ref] = ev.compare(raw[name],raw[ref])
        current['qualified'] = ev.judge(stats['Dense'],current,current['vsDense'])[0]
        if name!='Early4':
            current['decision'] = decision(current,stats['Search'],current['vsSearch'][1],
                                           current['vsEarly4'][1])
            print(name,current['decision'],current['gain'])
    stats.update(setup=digest(out/'setup.json'),decision=stats['Near4']['decision'])
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
