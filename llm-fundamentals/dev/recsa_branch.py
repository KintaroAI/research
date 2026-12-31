"""F529. Hold the locator and index partition fixed. Train parent summaries."""
from pathlib import Path
import time
import sys
import numpy as np
import torch
import recsa_distractors as train
import recsa_locator as loc
import recsa_merger as tree
from subword_common import HERE,digest,load,write,observations,bind,vector,cosine

SPEC=HERE.parent/'tasks/00517-recsa-branch.json'
MODULES=['recsa_merger','recsa_branch','test_recsa_branch','audit529']
PINS=('89ab7cd03524cc1a06340179ea746c1c794cf0bfd09364606a2eb2442d4ccd31',
      'f88d10aa367f5fd6a8d6c2ef08eb0fcc3b5d697e50e574679ecaa368788663bd')
eq=np.testing.assert_array_equal


def sources(folder):
    f257=folder/'exp_00257/001_corpus'
    f441=folder/'exp_00441/001_locate'
    f520=folder/'exp_00520/001_mining'
    cfg=bind(f257,SPEC,MODULES)
    for p,sha in zip((f441,f520),PINS):
        assert digest(p/'verified.json')==digest(p/'scores.json')==sha
        check=load(p/'verified.json')
        assert digest(p/'outputs.npz')==check['raw'] and digest(p/'setup.json')==check['setup']
        old=load(p/'setup.json')
        assert old['f257']==cfg['f257']
        cfg[p.name]=sha
        for k,h in old['code'].items():
            assert digest(HERE/(k+'.py'))==h
            cfg['code'][k]=h
    assert old['device']==cfg['device']
    cp=f520/'Hard-2048.pt'
    cfg['locator']=digest(cp)
    assert cfg['locator']==check['training']['Hard']['weights'][-1]
    assert digest(f441/'pairs.npz')==load(f441/'setup.json')['pairs']
    state=torch.load(cp,map_location='cpu',weights_only=True)
    predictor=loc.fresh(state['words'][:-1])
    predictor.load_state_dict(state)
    predictor.eval().requires_grad_(False)
    with np.load(f441/'pairs.npz') as f:
        (k,q,noise),_=train.sources(f257,dict(f))
    with np.load(f520/'outputs.npz') as f:
        panel={k:f[k] for k in f if k.startswith('Hard_') or k in ['cue','positions','oracle','borders']}
    return cfg,predictor,k,q,noise,panel


@torch.no_grad()
def sample(predictor,k,q,noise):
    before=vector(predictor).clone()
    keys=loc.embed(predictor,np.concatenate([k,noise]),0)[0].float().cpu().numpy()
    queries=loc.embed(predictor,q,1)[0].float().cpu().numpy()
    assert torch.equal(vector(predictor),before)
    a,b,t=tree.banks(keys)
    target=np.take_along_axis(b,t,1)
    assert np.all(target[:1024]<131072) and np.all(target[1024:]>=131072)
    assert len(a)==1056
    return dict(draw=a.astype('i4'),order=b.astype('i4'),target=t.astype('i4')),keys[b],queries[target]


@torch.no_grad()
def walk(panel,models,raw,pilot=False):
    arms=['Mean'] if pilot else [*tree.ARMS,'Damaged']
    durations={arm:0. for arm in arms}
    for arm in arms:
        raw[arm+'_idx']=np.empty((384,8),dtype=np.int64)
        raw[arm+'_work']=np.zeros(384,dtype=np.int64)
    total=0
    for i,(lo,hi) in enumerate(zip(panel['borders'][:-1],panel['borders'][1:])):
        keys=panel['Hard_keys'][lo:hi]
        query=panel['Hard_queries'][i]
        tick=time.perf_counter()
        path,rows=tree.levels(keys,'Group',0)
        durations['Mean']+=time.perf_counter()-tick
        total+=sum(len(x) for _,x in path[:-1])
        if pilot:
            scores=(torch.as_tensor(keys,device='cuda')*torch.as_tensor(query,device='cuda')).sum(1)
            exact=np.argsort(-scores.cpu().numpy(),kind='stable')[:8]
            eq(exact+lo,panel['Hard_Scan'][i])
            if i<32:
                selection=tree.search((path,rows),keys[0],len(keys))[0][0]
                assert selection==0
        for arm in arms:
            if arm=='Mean':
                idx=path
            else:
                tick=time.perf_counter()
                if arm!='Damaged':
                    vectors=tree.messages(models[arm],path)
                idx=tree.replace(path,vectors,arm=='Damaged')
                durations[arm]+=time.perf_counter()-tick
            sel,work=tree.search((idx,rows),query)
            raw[arm+'_idx'][i]=sel+lo
            raw[arm+'_work'][i]=work
    eq(raw['Mean_idx'],panel['Hard_Group'])
    eq(raw['Mean_work'],panel['Hard_work'])
    hit=(panel['positions'][raw['Mean_idx']]//8==panel['cue'][:,None]//8)
    assert hit.any(1).sum()==199 and hit[:,0].sum()==126
    return dict(seconds=durations,internal_slots=total)


def tensors(keys,queries,labels):
    return [torch.as_tensor(a,device='cuda') for a in (keys,queries,labels.astype('i8'))]


@torch.no_grad()
def validate(model,banks):
    return torch.stack([tree.loss(model,*(a[i:i+4] for a in banks))
                        for i in range(1024,1056,4)]).mean(0).cpu().numpy()


def step(model,opt,banks,idx,lr):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]['lr']=float(lr)
    costs=tree.loss(model,*(a[idx] for a in banks))
    loss=costs.mean()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack((loss.detach(),norm))


def fit(out,arm,banks,order,verify):
    model=tree.fresh(arm)
    opt=torch.optim.AdamW(model.parameters(),.0005,weight_decay=.01,fused=True)
    schedule=cosine(4096,128,.0005)
    step_rows=torch.as_tensor(order,device='cuda')
    anchor=validate(None,banks)
    val=[validate(model,banks)]
    np.testing.assert_allclose(val[0],anchor,atol=1.e-5,rtol=0)
    history=[]
    start=time.perf_counter()
    for j,idx in enumerate(step_rows,1):
        if not verify:
            history.append(step(model,opt,banks,idx,schedule[j-1]))
        if j in (512,2048,4096):
            fn=out/f'{arm}-{j}.pt'
            if verify:
                model.load_state_dict(torch.load(fn,map_location='cuda',weights_only=True))
            else:
                torch.save(model.state_dict(),fn)
            val.append(validate(model,banks))
            print(arm,j,'loss',val[-1].mean(),'seconds',round(time.perf_counter()-start,1),flush=True)
            assert np.isfinite(val[-1]).all()
            if j<4096:
                assert val[-1].mean()<=1.25*anchor.mean()
    file=out/f'{arm}.npy'
    if verify:
        trace=np.load(file)
    else:
        trace=torch.stack(history).cpu().numpy()
        np.save(file,trace)
    assert trace.shape==(4096,2) and np.isfinite(trace).all()
    return model.cpu().eval(),np.stack(val),time.perf_counter()-start


def main(mode,out,data):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.28)
    cfg,predictor,k,q,noise,panel=sources(data)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'setup.json'
    timer=time.perf_counter()
    r,keys,queries=sample(predictor,k,q,noise)
    print('Prepared 1056 banks',round(time.perf_counter()-timer,1),flush=True)
    banks=tensors(keys,queries,r['target'])
    r['steps']=tree.schedule()
    if mode=='preflight':
        from test_recsa_branch import tests
        tests()
        walk(panel,{},r,True)
        for arm in tree.ARMS[1:]:
            model=tree.fresh(arm)
            before=vector(model).clone()
            opt=torch.optim.AdamW(model.parameters(),lr=.0005,fused=True)
            step(model,opt,banks,r['steps'][0],.0005/128)
            assert not torch.equal(vector(model),before)
        cfg['observations']=observations(SPEC,dict(archives=(0,3),banks=(0,1056),
                      replay=(0,384),algebra=(0,6),self=(0,32),verdict=(0,4)))
        write(path,cfg)
        print('Reproduced F520 baseline, training support and control paths.')
        return
    info=load(path)
    assert all(info[k]==v for k,v in cfg.items()) and not any(row['value'] for row in info['observations'])
    verify=mode=='verify'
    models={}
    stats={}
    for arm in tree.ARMS[1:]:
        models[arm],r[arm+'_val'],stats[arm]=fit(out,arm,banks,r['steps'],verify)
    timing=walk(panel,models,r)
    raw=out/'outputs.npz'
    if verify:
        with np.load(raw) as saved:
            assert set(saved)==set(r)
            for name,x in r.items():
                eq(x,saved[name],strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f,**r)
        write(out/'time.json',dict(fit=stats,build=timing))
    scores=tree.describe(panel,r)
    print(scores,flush=True)
    files=sorted([*out.glob('*.pt'),*out.glob('*.npy'),out/'time.json'])
    assert len(files)==9
    write(out/('verified.json' if verify else 'scores.json'),dict(setup=digest(path),raw=digest(raw),
          files={f.name:digest(f) for f in files},scores=scores,decision=scores['Residual']['decision']))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
