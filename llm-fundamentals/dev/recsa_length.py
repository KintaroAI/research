"""F435. Hold IDs and update count constant across two training lengths."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_continue as train
from recsa_continue import fast,fit,prompt
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00423-recsa-length.json'
MODULES = fast.MODULES+['recsa_continue','recsa_length','test_recsa_length','audit435']
CASES = ('all','Base','Lead4096','Gap4096','Lead16384','Gap16384')


def measures(raw):
    results = {}
    for name in CASES:
        results[name] = fit.ev.wins(dict(scores=raw[name+'_scores']))
    results['short'] = raw['1024'].mean(1)
    results['long'] = raw['4096'].mean(1)
    results['tail'] = raw['4096'][:,-1024:].mean(1)
    return results


def area(raw):
    data = measures(raw)
    out = {k:int(v.sum()) if k in CASES else float(v.mean()) for k,v in data.items()}
    out['opened'] = {k:int(raw[k+'_hit'].any((2,3)).sum()) for k in CASES if k+'_hit' in raw}
    return out


def interval(delta):
    rng = np.random.default_rng(4352)
    sample = rng.integers(len(delta),size=(5000,len(delta)))
    lo,hi = np.quantile(delta[sample].mean(1),[.025,.975])
    return [float(delta.mean()),float(lo),float(hi)]


def verdict(a,b,diff):
    gap = b['Gap4096']>=32 and b['Gap4096']-a['Gap4096']>=10
    stable = (5*b['Lead4096']>=4*b['Base'] and b['short']-a['short']<=.03
              and 10*b['all']>=9*a['all'])
    local = diff['tail'][0]>=.02 and b['Lead4096']-a['Lead4096']>=10
    def outcome(point,lo):
        return 'negative' if not point else 'success' if lo>0 else 'inconclusive'
    return dict(gap=outcome(gap and stable,diff['Gap4096'][1]),
                local=outcome(local,min(diff['Lead4096'][1],diff['tail'][1])))


def compare(short,long):
    s,l = measures(short),measures(long)
    delta = {k:interval((l[k]-s[k])*(1 if k in CASES else -1)) for k in s}
    return dict(change=delta,**verdict(area(short),area(long),delta))


def archives(setup,f431,f433):
    for label,folder in [('f431',f431),('f433',f433)]:
        scores = load(folder/'verified.json')
        assert scores==load(folder/'scores.json') and scores['setup']==digest(folder/'setup.json')
        prev = load(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        for k in ('device_id','f415','f420','f423'):
            assert prev[k]==setup[k]
        setup[label] = digest(folder/'verified.json')
    assert len(scores['runs'])==2
    for i,item in enumerate(scores['runs']):
        assert item['fidelity'] and digest(f433/f'pass{i}/Learned-800.pt')==item['checkpoints'][-1]
    assert digest(f431/'predictions.npz')==load(f431/'verified.json')['raw']


def check_update(model,pools,row,n):
    before = {k:v.clone() for k,v in model.state_dict().items()}
    fixed = vector(pools) if pools is not None else None
    model.rot = prompt.bench.rotations(4096,'cuda')
    x,_ = train.inputs(row,n)
    broken = x.clone()
    broken[:,n//2:] = 0
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        a,b = [train.forward(model,pools,inp)[:,:n//2] for inp in (x,broken)]
        assert torch.equal(a,b)
    result = train.step(model,fit.optimizer(model),pools,row,n,.00005)
    assert result[1]>0 and torch.isfinite(result).all()
    if pools is not None:
        fit.verify_params(model,before,pools,fixed)
    assert not torch.equal(before['table.weight'],model.table.weight)
    assert torch.equal(before['table.weight'][10000:],model.table.weight[10000:])
    model.load_state_dict(before)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    print('step',n,'tree',pools is not None,result.tolist())


def qualify(f431,models,data,batch,rate,dev):
    saved = dict(np.load(f431/'predictions.npz'))
    for key in ('chosen','cue','q','tgt','insert','sentence'):
        np.testing.assert_array_equal(data[key],saved[key])
    assert len(rate)==len(batch)==16384 and dev.shape==(4,4097)
    np.testing.assert_allclose(rate[[0,255,13311,-1]],np.array([1/256,1,1,.01])*.00005)
    for seq in [*batch.split(256),dev]:
        for n in train.LENGTHS:
            for i in (0,1):
                view = seq[:,i:i+4096].reshape(-1,n)
                assert torch.equal(view.flatten(),seq[:,i:i+4096].flatten())
    for n in train.LENGTHS:
        x,y = train.inputs(dev[0],n)
        assert torch.equal(x.flatten(),dev[0,:-1]) and torch.equal(y.flatten(),dev[0,1:])
        v = torch.nn.functional.cross_entropy(torch.zeros(4096,8),y.flatten().cpu()%8)
        assert abs(float(v)/np.log(2)-3)<1.e-5
    for arm,(model,pools) in models.items():
        for name in ['Base','Lead4096','Gap4096']:
            raw = train.probe(model,pools,data,name)
            for k,v in raw.items():
                np.testing.assert_array_equal(v,saved[f'{name}_{arm}_{k}'])
        for n in train.LENGTHS:
            check_update(model,pools,batch[0],n)
    return observations(SPEC,dict(sources=(0,4),matched=(0,16384),replay=(0,6),steps=(0,4),
                                  validation=(0,2),decision=(0,6)))


def main(mode,out,*args):
    f257,f420,f431,f433 = args[0],*args[-3:]
    setup,panel,models = fast.base.sources(SPEC,MODULES,*args[:-2])
    archives(setup,f431,f433)
    data = prompt.make(panel,f257)
    idx,batch,rate = train.batches(f257)
    dev,report = train.evalrows(f257)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        setup['observations'] = qualify(f431,models,data,batch,rate,dev)
        write(out/'setup.json',setup)
        print('Verified both starting readers, inputs, targets, masks, controls and updates.')
        return
    verify = mode=='verify'
    assert verify or mode=='run'
    prev = load(out/'setup.json')
    setup['observations'] = prev['observations']
    assert prev==setup and all(r['value']==0 for r in prev['observations'])
    stats = dict(setup=digest(out/'setup.json'))
    records = {}
    for arm in train.ARMS:
        kind = 'Dense' if arm.startswith('Dense') else 'Learned'
        pools = models[kind][1]
        model = fit.ev.load_reader(f420/(kind+'-800.pt'))
        if not verify:
            assert not train.savepoint(out,arm,512).exists()
            train.train(out,arm,model,pools,batch,idx,rate,dev)
        records[arm],log = train.score(out,arm,model,pools,dev,report,panel,data,verify)
        stats[arm] = dict(log,**area(records[arm]))
        print(arm,area(records[arm]),flush=True)
        del model
        if arm.endswith('Long'):
            stats[kind] = compare(records[kind+'Short'],records[arm])
            print(kind,stats[kind],flush=True)
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
