"""F545. Does reading exact terms improve ranking on two fixed sets of competitors?"""
from pathlib import Path
import sys
import numpy as np
import torch

from subword_common import HERE,bind,digest,load,write,vector,observations
from recsa_mining import save
import recsa_canopy
import recsa_interaction_data as data
import recsa_interaction_model as model

SPEC=HERE.parent/'tasks/00533-recsa-interaction.json'
CODES=['recsa_interaction','recsa_interaction_data','recsa_interaction_model',
       'audit545','test_recsa_interaction','lexbank_index']


def histories(root):
    prev,files,_,banks=recsa_canopy.sources(root)
    cfg=bind(files[257],SPEC,CODES)
    cfg['code'].update(prev.pop('code'))
    past=files[540]=root/'exp_00540/001_canopy'
    report=load(past/'verified.json')
    assert report==load(past/'scores.json') and digest(past/'setup.json')==report['setup']
    assert digest(past/'outputs.npz')==report['raw'] and digest(past/'fit.npz')==report['fit']
    for n,p in files.items():
        cfg['f'+str(n)]=digest(p/'verified.json')
    with np.load(files[478]/'sources.npz') as f:
        source=dict(f)
    return cfg,files,source,banks


def controls(data_train,batch,source,net,files):
    from test_recsa_interaction import tests,counts
    tests()
    words=data.stream(files[257],'train')
    pos=np.load(files[540]/'fit.npz')['offsets']
    g=np.arange(64)
    f=data_train['Val_x'][g,0,4:]
    prior=net.prior.cpu().numpy()
    mask=net.letters.cpu().numpy()
    ref=[]
    for i,h in zip(pos[49152:49216],pos[data_train['Val_ids'][g,0]+49152]):
        ref.append(counts(words[i+224:i+320],words[h:h+128],prior,mask))
    np.testing.assert_allclose(ref,f,rtol=1e-6,atol=1e-5)
    x,y=batch['Train']
    for k in model.ARMS:
        net=model.fresh(k)
        before=vector(net)
        sel=torch.arange(256,device='cuda')
        perm=torch.randperm(16,device='cuda')
        torch.testing.assert_close(model.score(net,k,x[sel])[:,perm],model.score(net,k,x[sel][:,perm]))
        opt=torch.optim.AdamW(net.parameters(),.003,fused=True)
        model.step(net,k,opt,(x,y),sel,.003/96)
        assert not torch.equal(before,vector(net))


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,files,source,banks=histories(root)
    net=data.encoder(files)
    fit=data.training(files,net,source)
    batch=model.inputs(fit)
    raw=data.deployment(files,net,source,banks)
    path=out/'setup.json'
    if mode=='preflight':
        controls(fit,batch,source,net,files)
        cfg['observations']=observations(SPEC,dict(archives=(0,6),separation=(0,55296),
                reference=(0,6144),features=(0,64),training=(0,3),outcomes=(0,9)))
        write(path,cfg)
        print('F545 archives, windows, original slots, interaction reference and updates passed.')
        return
    prev=load(path)
    assert all(prev[k]==v for k,v in cfg.items()) and all(x['value']==0 for x in prev['observations'])
    verify=mode=='verify'
    nets={}
    logs={}
    for k in model.ARMS:
        nets[k],logs[k]=model.fit(k,fit,batch,out,verify)
    model.rank(nets,fit,raw)
    metrics=model.measures(raw)
    report=dict(setup=digest(path),training=logs,decision=metrics['Fold']['decision'],
                metrics=metrics,fit=save(out/'fit.npz',fit,verify),raw=save(out/'outputs.npz',raw,verify))
    print(metrics)
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
