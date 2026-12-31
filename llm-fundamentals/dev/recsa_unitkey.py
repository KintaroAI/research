"""F547. Do different memory lengths change the predictions of a fixed reader?"""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,digest,load,bind,write,observations
from recsa_interaction import histories
from recsa_canopy_search import replay
from recsa_mining import save
from recsa_utility_data import check
from recsa_unitkey_read import controls,deploy
from recsa_unitkey_search import search
from recsa_unitkey_stats import statistics

SPEC=HERE.parent/'tasks/00535-recsa-unitkey.json'
MODULES=['recsa_unitkey','recsa_unitkey_read','recsa_unitkey_search','recsa_unitkey_stats',
         'recsa_utility_data','recsa_utility_model','audit524','audit547','test_recsa_unitkey']


def sources(root):
    prev,files,source,banks=histories(root)
    cfg=bind(files[257],SPEC,MODULES)
    cfg['code'].update(prev.pop('code'))
    files.update({258:root/'exp_00258/001_dense',524:root/'exp_00524/001_utility',
                  545:root/'exp_00545/001_interaction'})
    check({k:files[k] for k in (258,370,441,478)})
    for n,p in files.items():
        cfg[f'f{n}']=digest(p/'verified.json')
    for n in (524,545):
        p=files[n]
        report=load(p/'verified.json')
        assert load(p/'scores.json')==report and digest(p/'setup.json')==report['setup']
        if n==524:
            for tag in ('478-reads','478-prior','training'):
                assert digest(p/(tag+'.npz'))==report['raw'][tag]
            assert digest(p/'Utility.pt')==report['training']['Utility']['weights']
        else:
            assert digest(p/'outputs.npz')==report['raw']
    return cfg,files,source,banks


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.29)
    cfg,files,source,banks=sources(root)
    preliminary=mode=='preflight'
    verify=mode=='verify'
    out.mkdir(exist_ok=True,parents=True)
    old=np.load(files[538]/'outputs.npz')
    started=np.load(files[540]/'outputs.npz')
    raw=[]
    for b,matrix in enumerate(banks):
        if preliminary:
            replay(matrix[0],old,b)
        r=search(matrix,old,started,b,not preliminary)
        raw.append(r)
        print('Reproduced all visited records',b,flush=True)
    n=sum((r['Restricted'][:,0]==r['truth']).sum() for r in raw)
    assert abs(n-load(files[545]/'verified.json')['metrics']['Fold']['totals']['Cosine'][0])<=2
    path=out/'setup.json'
    if preliminary:
        from test_recsa_unitkey import tests
        tests()
        controls(files,source)
        cfg['observations']=observations(SPEC,dict(archives=(0,len(files)),sources=(0,3072),
                              coverage=(0,6144),utility=(0,128),changes=(0,19),reports=(0,3)))
        write(path,cfg)
        print('F547 historic sums, restricted cosine, all recent and 128 prior and pricing controls passed.')
        return
    pre=load(path)
    assert all(pre[k]==v for k,v in cfg.items()) and all(i['value']==0 for i in pre['observations'])
    deploy(files,source,banks,raw)
    report=statistics(raw)
    flat={str(b)+'_'+k:v for b,r in enumerate(raw) for k,v in r.items()}
    report.update(setup=digest(path),raw=save(out/'outputs.npz',flat,verify))
    print(report['decision'],report['choices'],report['ci'])
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
