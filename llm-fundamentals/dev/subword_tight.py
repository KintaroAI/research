"""F319. Change only the initial weights of F291 Learned."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit280
import audit291
import dictionary_root as root
import subword_dictionary as fit
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,write
from subword_recursion import panel
from test_subword_dictionary import boundaries

SPEC = HERE.parent/'tasks/00307-subword-tight.json'
MODULES = ['subword_codec','subword_tree','subword_recursion','subword_precision',
           'audit266','audit270','subword_binary','trit_wire','subword_trits',
           'test_subword_trits','audit280','dictionary_root','subword_dictionary',
           'audit291','test_subword_dictionary','subword_tight','audit319','test_subword_tight']


def meets(row,paired):
    return (row['acc']>=.9 and row['acc']>=row['shuffle']+.3 and row['constant']==0
            and paired['original']['ci95'][0]>0)


def controls():
    x = dict(acc=.90,shuffle=.60,constant=0)
    y = dict(original=dict(ci95=[.0001,.1]))
    assert meets(x,y)
    for k,v in [('acc',.89),('shuffle',.61),('constant',1)]:
        assert not meets({**x,k:v},y)
    y['original']['ci95'][0] = 0
    assert not meets(x,y)


def differences(ids,current,past,initial):
    assert ids.shape==current.shape==past.shape==initial.shape==(2048,64)
    now,old,before = [x==ids for x in (current,past,initial)]
    return dict(original=audit291.interval(now.mean(1)-old.mean(1)),
                exact=audit291.interval(now.all(1).astype(float)-old.all(1)),
                initial=audit291.interval(now.mean(1)-before.mean(1)))


def replay(model,ids,prior):
    observed = fit.evaluate(model,ids,prior=prior)
    assert observed.keys()==prior.keys()
    for k in prior:
        if k!='cost':
            np.testing.assert_array_equal(observed[k],prior[k])
    gap = float(np.abs(observed['cost']-prior['cost']).max())
    assert gap<=1e-5
    return gap


def inputs(f257,f263,f270,f291,f314):
    cfg = bind(f257,SPEC,MODULES)
    assert '3090' in cfg['device'] and torch.get_float32_matmul_precision()=='highest'
    source = stream(f257,'train')
    starts,rates,_ = fit.binary.schedule('Sign',len(source))
    cfg.update(starts=fingerprint(starts),f263=digest(f263/'verified.json'),
               f270=digest(f270/'verified.json'))
    ids,val = panel(f257,'report'),panel(f257,'validation')
    audit280.controls(f263,f270,cfg,ids,starts)
    for tag,folder,name in [('f291',f291,'Learned'),('f314',f314,'Eight')]:
        record = load(folder/'verified.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        meta = load(folder/'setup.json')
        for k in ('f257','f263'):
            assert meta[k]==cfg[k]
        for k,h in meta['code'].items():
            assert h==digest(HERE/(k+'.py'))
        info = record['updates'][name]
        for k,ext in [('weights','.pt'),('log','-updates.npz'),('raw','.npz')]:
            assert digest(folder/(name+ext))==info[k]
        if name=='Learned':
            assert cfg['device']==meta['device'] and meta['f270']==cfg['f270']
            audit280.check_steps(folder,name,info,starts)
            with np.load(folder/'Learned-updates.npz') as log:
                np.testing.assert_array_equal(log['rates'],rates)
        else:
            assert info['steps']==30000
        cfg[tag] = digest(folder/'verified.json')
    original = dict(np.load(f291/'Learned.npz'))
    assert audit291.measure(ids,original,'Learned')==load(f291/'verified.json')['arms']['Learned']
    return cfg,source,starts,rates,ids,val,original


def preflight(out,cfg,ids,val,original,f291,f314):
    controls()
    boundaries('cuda')
    replay(root.fresh(f291/'Learned.pt','Learned'),ids,original)
    cfg['replayed'] = True
    model = root.fresh(f314/'Eight.pt','Learned')
    assert not model.base.table.weight.grad
    with np.load(f314/'Eight.npz') as old:
        np.testing.assert_array_equal(ids,old['ids'])
        now = fit.evaluate(model,ids)
        cfg['match'] = float((now['unconstrained']==old['pred'][3,0]).mean())
        assert cfg['match']>=.99
    first = fit.wire_control(model,val.copy())
    other = fit.wire_control(root.fresh(f314/'Eight.pt','Fixed'),val.copy())
    for a,b in zip(first,other,strict=True):
        np.testing.assert_array_equal(a,b)
    fit.check(model,val)
    checks = dict(prior=5,order=40000,archive=2048,indices=4096,wire=2,
                  gradient=4,updates=2,decision=5)
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in checks.items()})
    write(out/'setup.json',cfg)


def main(mode,out,f257,f263,f270,f291,f314):
    assert mode in ('preflight','run','verify')
    cfg,source,starts,rates,ids,val,original = inputs(f257,f263,f270,f291,f314)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,cfg,ids,val,original,f291,f314)
    meta = load(out/'setup.json')
    assert meta.pop('observations') and meta.pop('replayed') and meta.pop('match')>=.99 and meta==cfg
    prior = load(out/'scores.json') if mode=='verify' else None
    result = dict(setup=digest(out/'setup.json'),arms={},frozen={},updates={},raw={})
    errors = {}
    initial = None
    for group,label in [('frozen','FrozenLearned'),('arms','Learned')]:
        if initial is None:
            model = root.fresh(f314/'Eight.pt','Learned')
        elif prior:
            info = result['updates']['Learned'] = prior['updates']['Learned']
            audit280.check_steps(out,'Learned',info,starts)
            model = root.fresh(out/'Learned.pt','Learned')
        else:
            model = root.fresh(f314/'Eight.pt','Learned')
            rows = torch.tensor(np.asarray(source),device='cuda',dtype=torch.int32).unfold(0,64,1)
            result['updates']['Learned'] = fit.train(out,model,rows,val,starts,rates)
        path = out/(label+'.npz')
        if prior:
            assert digest(path)==prior['raw'][label]
            raw = dict(np.load(path))
            errors[label] = replay(model,ids,raw)
        else:
            raw = fit.evaluate(model,ids)
            with path.open('xb') as f:
                np.savez(f,**raw)
        result['raw'][label] = digest(path)
        row = result[group]['Learned'] = audit291.measure(ids,raw,'Learned')
        print(label,row['acc'],row['exact'])
        if initial is None:
            initial = raw['pred']
        else:
            result['updates']['Learned']['raw'] = result['raw'][label]
    paired = result['paired'] = differences(ids,raw['pred'],original['pred'],initial)
    result['decision'] = 'success' if meets(row,paired) else 'negative'
    if prior:
        assert result==prior
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
