"""F544. Train on other stories, read two older passages with a small copy head."""
from pathlib import Path
import sys

import numpy as np
import torch
from subword_common import HERE,bind,digest,load,write,vector,observations
from recsa_mining import save
from recsa_utility_data import check,reader
import recsa_canopy
import recsa_pointer_data as corpus
import recsa_pointer_model as model
from recsa_pointer_eval import forecasts,statistics

SPEC=HERE.parent/'tasks/00532-recsa-pointer.json'
MODULES=['recsa_pointer','recsa_pointer_data','recsa_pointer_model','recsa_pointer_eval',
         'recsa_utility_data','test_recsa_pointer','audit544']


def sources(root):
    info,files,_,_=recsa_canopy.sources(root)
    cfg=bind(files[257],SPEC,MODULES)
    cfg['code'].update(info.pop('code'))
    files.update({258:root/'exp_00258/001_dense',524:root/'exp_00524/001_utility'})
    # Validate individual panels separately. Their paired rows are assembled below.
    check({k:files[k] for k in (258,370,441,478)})
    for n,p in files.items():
        cfg[f'f{n}']=digest(p/'verified.json')
    p=files[524]
    saved=load(p/'verified.json')
    assert saved==load(p/'scores.json') and digest(p/'setup.json')==saved['setup']
    assert digest(p/'478-reads.npz')==saved['raw']['478-reads']
    return cfg,files


def control(lm,emb,parts,data,meta):
    from test_recsa_pointer import tests
    tests()
    forecasts(lm,emb,data,{},meta,control=True)
    g=model.batch({k:v[:32] for k,v in data['Rare'].items()})
    tokens=g['text']
    change=tokens.clone()
    cut=torch.arange(32,device='cuda')
    mask=torch.arange(128,device='cuda')[None]>=96+cut[:,None]
    change[mask]=(change[mask]+137)%10000
    head=model.fresh('Pointer')
    with torch.no_grad():
        head.gate[2].weight.normal_()
        def visible(x):
            h,e,_,z=model.read(lm,x)
            return (z,*head(emb,h,e,x[:,95:-1],g['records'],g['cos']))
        for x,y in zip(visible(tokens),visible(change)):
            assert torch.equal(x[cut,cut],y[cut,cut])
    for arm in ('Count','Pointer'):
        net=model.fresh(arm)
        opt=torch.optim.AdamW(net.parameters(),fused=True)
        before=vector(net)
        model.step(net,opt,parts['Train'],emb,torch.arange(128,device='cuda'),1)
        assert not torch.equal(vector(net),before)


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.45)
    out.mkdir(parents=True,exist_ok=True)
    cfg,files=sources(root)
    print('Archives verified.',flush=True)
    meta,data=corpus.deployment(files)
    log,parts=corpus.fit_records(files)
    lm=reader(files[258])
    emb=model.table(lm)
    for name,part in parts.items():
        parts[name]=model.batch(part)
        model.cache(lm,parts[name])
        print(name,'states ready',flush=True)
    path=out/'setup.json'
    if mode=='preflight':
        control(lm,emb,parts,data,meta)
        cfg['observations']=observations(SPEC,dict(archives=(0,7),separation=(0,36864),
               recent=(0,6144),retrieval=(0,4096),causal=(0,32),pointer=(0,4),scoring=(0,6)))
        write(path,cfg)
        print('Reproduced Recent. Separation, access, causality and prediction controls passed.')
        return
    conf=load(path)
    assert all(conf[k]==v for k,v in cfg.items()) and all(g['value']==0 for g in conf['observations'])
    verify=mode=='verify'
    rng=np.random.default_rng(5442)
    log['order']=np.stack([rng.permutation(65536) for _ in range(16)]).reshape(-1,128).astype('i4')
    heads,training={},{}
    for arm in ('Count','Pointer'):
        heads[arm],training[arm]=model.fit(arm,out,parts,emb,log,verify)
    fit=save(out/'fit.npz',log,verify)
    heads['Wrong']=heads['Pointer']
    raw=forecasts(lm,emb,data,heads,meta)
    results=statistics(raw)
    report=dict(setup=digest(path),training=training,fit=fit,raw=save(out/'pred.npz',raw,verify),
                results=results,decision=results['Rare']['decision'])
    print(report['decision'],results['Rare']['ci'],results['Fold']['ci'])
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
