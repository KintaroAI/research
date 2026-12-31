"""F548. Train without inserting missing positives into strong candidate pools."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,digest,load,write,observations
from recsa_mining import save
from recsa_interaction import histories
import recsa_admitted_data as slate
import recsa_admitted_fit as fitters
from recsa_admitted_result import summary

SPEC = HERE.parent/'tasks/00536-recsa-admitted.json'
MODS = ['recsa_admitted','recsa_admitted_data','recsa_admitted_fit','recsa_admitted_result',
        'test_recsa_admitted','audit548','audit548_fit','recsa_mining']


def archives(root):
    cfg,files,source,banks = histories(root)
    f = files[545] = root/'exp_00545/001_interaction'
    report,previous = load(f/'verified.json'),load(f/'setup.json')
    assert report==load(f/'scores.json') and report['setup']==digest(f/'setup.json')
    for k,name in [('fit','fit.npz'),('raw','outputs.npz')]:
        assert digest(f/name)==report[k]
    assert all(previous[k]==v for k,v in cfg.items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg.update(spec_sha256=digest(SPEC),f545=digest(f/'verified.json'))
    for module in MODS:
        cfg['code'][module] = digest(HERE/(module+'.py'))
    for module,sha in cfg['code'].items():
        assert sha==digest(HERE/(module+'.py'))
    fit,original = (dict(np.load(f/file)) for file in ('fit.npz','outputs.npz'))
    return cfg,files,source,banks,fit,original


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.35)
    out.mkdir(exist_ok=True,parents=True)
    cfg,files,source,banks,fit,original = archives(root)
    record,cfg['support'] = slate.slate(files,fit)
    raw = slate.exact(original,banks)
    path = out/'setup.json'
    if mode=='preflight':
        from audit548_fit import membership
        from test_recsa_admitted import tests
        tests()
        membership(record,fit,files[540],pilot=True)
        fitters.check(record,fit)
        slate.anchors(files,source,banks,fit,original)
        cfg['observations'] = observations(SPEC,dict(archives=(0,7),separation=(0,55296),
            fit=(0,len(record['Train_found'])),validate=(0,len(record['Val_found'])),
            historical=(0,6144),membership=(0,128),learning=(0,6),outcomes=(0,7)))
        write(path,cfg)
        print('Membership, fixed examples, F545 replay and fit controls passed',flush=True)
        return
    prev = load(path)
    assert all(cfg[k]==prev[k] for k in cfg) and all(o['value']==0 for o in prev['observations'])
    verify = mode=='verify'
    logs,models = fitters.fit_all(fit,record,out,verify)
    fitters.rankings(record,original,raw,models)
    assert all(np.isfinite(v).all() for v in [*record.values(),*raw.values()])
    result = summary(original,raw)
    result.update(fit=save(out/'fit.npz',record,verify),raw=save(out/'outputs.npz',raw,verify),
                  training=logs,setup=digest(path))
    print(result['decision'],flush=True)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
