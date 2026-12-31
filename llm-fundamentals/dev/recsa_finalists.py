"""F551. Test the words actually predicted after reranking."""
from pathlib import Path
import sys

import torch
from subword_common import HERE,load,write,digest,observations
from recsa_mining import save
import recsa_sharedprice_data as base
import recsa_finalists_data as data
from recsa_finalists_eval import assess

SPEC=HERE.parent/'tasks/00539-recsa-finalists.json'
CODE=['recsa_finalists','recsa_finalists_eval','recsa_finalists_data','test_recsa_finalists',
      'audit551','audit524','audit544','recsa_mining']


def archives(root):
    cfg,paths,models,panel=base.setup(root)
    paths.update({545:root/'exp_00545/001_interaction',546:root/'exp_00546/001_sharedprice',
                  548:root/'exp_00548/001_admitted'})
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg['spec_sha256']=digest(SPEC)
    for k in CODE:
        cfg['code'][k]=digest(HERE/(k+'.py'))
    for n in (545,546,548):
        p=paths[n]
        verified=load(p/'verified.json')
        assert verified==load(p/'scores.json') and verified['setup']==digest(p/'setup.json')
        cfg['archives'][str(n)]=digest(p/'verified.json')
        if n==546:
            assert verified['raw']['Shared']==digest(p/'Shared.npz')
        else:
            assert verified['raw']==digest(p/'outputs.npz')
    return cfg,paths,models,panel


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.29)
    cfg,paths,models,panel=archives(root)
    ids=data.slates(paths,panel)
    print('All original and altered finalist sets checked',flush=True)
    gate=out/'setup.json'
    if mode=='preflight':
        from test_recsa_finalists import tests
        tests()
        data.qualify(models,paths,panel,ids)
        out.mkdir(exist_ok=True,parents=True)
        cfg['observations']=observations(SPEC,dict(archives=(0,len(cfg['archives'])),
                         support=(0,3072),addresses=(0,6144),costs=(0,256),outcomes=(0,7)))
        write(gate,cfg)
        print('Qualified addresses and both readers.')
        return
    pre=load(gate)
    assert all(pre[k]==v for k,v in cfg.items()) and all(i['value']==0 for i in pre['observations'])
    raw,work=data.compute(models,paths,panel,ids)
    assert base.frozen(models)==cfg['frozen']
    verify=mode=='verify'
    stats=assess(raw)
    result=dict(results=stats,setup=digest(gate),work=work,decision=stats['Fold_Shared']['decision'],
                raw=save(out/'outcomes.npz',raw,verify))
    print('Views read',work)
    for k,v in stats.items():
        print(k,v['decision'],'gain balanced',v['ci']['balanced'])
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
