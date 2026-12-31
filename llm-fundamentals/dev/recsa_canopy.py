"""F540. Train passage clusters, then insert only the learned internal keys."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from subword_common import HERE,digest,load,write,observations,bind,vector
from recsa_mining import save
import recsa_chain
import recsa_canopy_data as corpus
import recsa_canopy_model as model
import recsa_canopy_search as search

SPEC=HERE.parent/'tasks/00528-recsa-canopy.json'
MODULES=['recsa_canopy','recsa_canopy_data','recsa_canopy_model','recsa_canopy_search',
         'test_recsa_canopy','audit540','recsa_merger','offset_model','recsa_mentions']
eq=np.testing.assert_array_equal


def sources(root):
    files={n:root/f'exp_{n:05d}/001_{s}' for n,s in ((257,'corpus'),(370,'offset'),(441,'locate'),
                                                    (478,'lexbank'),(538,'chain'))}
    cfg=bind(files[257],SPEC,MODULES)
    extra,matrices=recsa_chain.inputs(root)
    cfg['code'].update(extra['code'])
    for n in (370,441,478,538):
        p=files[n]
        saved=load(p/'verified.json')
        assert saved==load(p/'scores.json') and digest(p/'setup.json')==saved['setup']
        cfg['f'+str(n)]=digest(p/'verified.json')
    assert digest(files[441]/'pairs.npz')==load(files[441]/'setup.json')['pairs']
    assert digest(files[370]/'Random-4096.pt')==load(files[370]/'verified.json')['training']['hashes']['Random-4096']
    assert load(files[478]/'setup.json')['f257']==cfg['f257']
    assert load(files[538]/'setup.json')['source']==cfg['f478']
    path=files[538]/'outputs.npz'
    assert digest(path)==saved['raw']
    with np.load(path) as f:
        old={k:f[k] for k in f if '_Fold_' in k}
    return cfg,files,old,matrices


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.38)
    out.mkdir(parents=True,exist_ok=True)
    cfg,files,old,matrices=sources(root)
    check=mode=='preflight'
    verify=mode=='verify'
    start=time.perf_counter()
    frozen,banks=corpus.prepare(files,matrices,check or verify)
    frozen['Mean_val']=model.valid(banks,'Local',None)
    print('Fit banks ready',round(time.perf_counter()-start,1),'baseline',frozen['Mean_val'].mean(),flush=True)
    path=out/'setup.json'
    if check:
        from test_recsa_canopy import tests
        tests()
        for b,(z,y,ask) in enumerate(matrices):
            search.replay(z,old,b)
        for arm in model.ARMS:
            net=model.fresh('Residual')
            before=vector(net)
            np.testing.assert_allclose(model.valid(banks,arm,net),frozen['Mean_val'],atol=1e-5,rtol=0)
            opt=torch.optim.AdamW(net.parameters(),.0005,weight_decay=.01,fused=True)
            model.step(banks,frozen,arm,net,opt,.0005/256,0)
            assert not torch.equal(vector(net),before)
        cfg['observations']=observations(SPEC,dict(sources=(0,5),separation=(0,55296),
              reference=(0,6144),training=(0,66),algebra=(0,6),outcomes=(0,6)))
        write(path,cfg)
        print('All bank, assignment, gradient and exact Wide F538 controls passed.')
        return
    conf=load(path)
    assert all(conf[k]==v for k,v in cfg.items()) and all(g['value']==0 for g in conf['observations'])
    nets,logs,results={},{},[]
    for arm in model.ARMS:
        nets[arm],logs[arm]=model.fit(banks,frozen,arm,out,verify)
    training=save(out/'fit.npz',frozen,verify)
    for b,(z,y,ask) in enumerate(matrices):
        r=search.route(z,old,b,nets)
        r.update(source=y,ids=ask)
        results.append(r)
    raw={str(b)+'_'+name:v for b,r in enumerate(results) for name,v in r.items()}
    report=search.statistics(results)
    report.update(setup=digest(path),fit=training,training=logs,raw=save(out/'outputs.npz',raw,verify))
    print(report['results'],report['checks'],report['decision'],flush=True)
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
