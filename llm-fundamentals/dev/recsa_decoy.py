"""F530. F525 calls and one real group read on paired histories with misleading evidence."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_transferage as prior
import recsa_deliver as reader
import recsa_decoy_route as route
import recsa_decoy_metrics as metrics
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00518-recsa-decoy.json'
MODULES = ['recsa_decoy','recsa_decoy_route','recsa_decoy_metrics','test_recsa_decoy','audit530']
eq = np.testing.assert_array_equal


def setup(paths):
    cfg,model,_,a = prior.inputs(paths[:-2])
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    for n,f in zip((516,525),paths[-2:],strict=True):
        src = load(f/'setup.json')
        r = load(f/'verified.json')
        assert r==load(f/'scores.json') and r['setup']==digest(f/'setup.json')
        assert r['raw']==digest(f/'outputs.npz') and src['device']==cfg['device']
        for mod,h in src['code'].items():
            assert h==digest(HERE/(mod+'.py'))
            cfg['code'][mod] = h
        cfg['f'+str(n)] = digest(f/'verified.json')
    assert src['files']['516']==cfg['f516'] and src['files']['441']==cfg['f441']
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    with np.load(paths[-2]/'outputs.npz') as old:
        for k,v in a.items():
            eq(v,old[k])
        for c in ('Lead','Gap'):
            for arm in ('Age4','Group'):
                for suffix in ('scores','first'):
                    tag = c+arm+'_'+suffix
                    a[tag] = old[tag]
    route.copies(a)
    route.calls(a,paths[-1],cfg)
    device = 1 if torch.cuda.device_count()>1 else 0
    if device:
        torch.cuda.set_per_process_memory_fraction(.12,device=device)
    with torch.cuda.device(device):
        cfg['locator_device'] = torch.cuda.get_device_name()
        route.proposals(cfg,a,paths)
        torch.cuda.empty_cache()
    for c in ('Lead','Gap'):
        current = metrics.read(a,c,a[c+'_calls'][2])
        ref = r['policies']['Learned'][c]
        assert 2*a[c+'_calls'][2].sum()==ref['calls']
        assert current['wins'].sum()==ref['pairs'] and current['both'].sum()==ref['both']
        assert current['first'].sum()==ref['first']
    return cfg,model,a


def predict(model,x,q,slots):
    """No scoring labels or condition supplied to the reader."""
    return reader.age.forward(model,x,'Age4',q),reader.forward(model,x,q,slots)[0]


def one(model,a,c,check):
    x = torch.as_tensor(a[c+'_ids'].reshape(768,-1),device='cuda',dtype=torch.long)
    q = torch.as_tensor(a[c+'_q'].repeat(2),device='cuda')
    opening = a[c+'Group_address'].repeat(2,axis=0)
    slots = torch.as_tensor(opening,device='cuda')
    scores,first = [],[]
    for i in range(0,4 if check else 768,4):
        sl = slice(i,i+4)
        z = torch.stack(predict(model,x[sl],q[sl],slots[sl]),dim=1)
        if check:
            changed = torch.where(torch.arange(16384,device='cuda')>q[sl,None],(x[sl]+133)%10000,x[sl])
            alt = torch.stack(predict(model,changed,q[sl],slots[sl]),dim=1)
            assert torch.equal(alt,z)
        # Score both fixed alternatives only after predicting the entire vocabulary.
        options = torch.tensor(a['tgt'][i//2:i//2+2].repeat(2,axis=0),dtype=torch.long,device='cuda')
        scores.append(z.double().log_softmax(-1).gather(-1,options[:,None,:].expand(-1,2,-1))/np.log(2))
        first.append(z.argmax(-1))
    logs = torch.cat(scores).reshape(-1,2,2,2).cpu().numpy()
    predictions = torch.cat(first).reshape(-1,2,2).cpu().numpy().astype('i2')
    assert np.isfinite(logs).all()
    fallback = opening[:logs.shape[0]*2:2,2]<0
    for field,v in [('scores',logs),('first',predictions)]:
        eq(v[fallback,:,0],v[fallback,:,1])
        for i,m in enumerate(('Age4','Group')):
            k = c+m+'_'+field
            if check:
                if c in ('Lead','Gap'):
                    eq(v[:,:,i],a[k][:2])
            else:
                a[k] = v[:,:,i]
    print('verified prefix' if check else 'forecast both views',c,len(logs),flush=True)


@torch.no_grad()
def main(mode,out,*paths):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    cfg,model,a = setup(paths)
    frozen = vector(model)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        import test_recsa_decoy
        test_recsa_decoy.fixtures()
        import test_recsa_transferage
        test_recsa_transferage.qualify(model,a)
        for c in metrics.CASES:
            one(model,a,c,True)
        assert torch.equal(frozen,vector(model))
        cfg['observations'] = observations(SPEC,dict(archives=(0,6),conflict=(0,768),
           visibility=(0,1536),search=(0,768),support=(0,cfg['exposed']),reader=(0,16),
           trigger=(0,768),arithmetic=(0,4),gates=(0,4)))
        write(path,cfg)
        print('Matched intervention, trigger, exposure, search and scoring controls passed')
        return
    initial = load(path)
    assert all(initial[k]==v for k,v in cfg.items()) and all(e['value']==0 for e in initial['observations'])
    for c in ('Agree','Conflict'):
        one(model,a,c,False)
    assert torch.equal(frozen,vector(model))
    result = metrics.summary(a)
    print(result['decision'],result['gain'],result['retention'])
    raw = out/'outputs.npz'
    if mode=='verify':
        with np.load(raw) as old:
            assert set(old.files)==set(a)
            for k,v in a.items():
                eq(old[k],v,strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f,**a)
    result.update(raw=digest(raw),setup=digest(path))
    if mode=='verify':
        assert result==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
