"""F554. Same F435 weights, short causal prompts around F543 Tree contacts."""
from pathlib import Path
import sys
import torch
from recsa_mining import save
from recsa_eval import load_reader
from subword_common import HERE,load,digest,observations,write
import recsa_reconnect_data as data
from recsa_reconnect_read import evaluate,pilot
from recsa_reconnect_stats import stats

SPEC=HERE.parent/'tasks/00542-recsa-reconnect.json'
CODE=['recsa_reconnect','recsa_reconnect_read','recsa_reconnect_data','recsa_reconnect_stats',
      'audit554','test_recsa_reconnect','recsa_eval','subword_model','subword_common','audit257','recsa_mining']


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.32)
    out.mkdir(exist_ok=True,parents=True)
    checkpoint,panel,references,cfg=data.sources(root)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg.update(code={k:digest(HERE/(k+'.py')) for k in CODE},
               spec_sha256=digest(SPEC),torch=str(torch.__version__),device=torch.cuda.get_device_name())
    lm=load_reader(checkpoint)
    path=out/'setup.json'
    cfg['pilot']=pilot(lm,panel)
    if mode=='preflight':
        from test_recsa_reconnect import tests
        tests()
        cfg['observations']=observations(SPEC,dict(archives=(0,2),separation=(0,2176),
                                 pilot=(0,128),dense=(0,32),statistics=(0,10)))
        write(path,cfg)
        print('F554 source, dense reader, causality, fallback and availability passed',cfg['pilot'])
        return
    pre=load(path)
    assert all(pre[k]==v for k,v in cfg.items()) and all(t['value']==0 for t in pre['observations'])
    verify=mode=='verify'
    for tag,r in references.items():
        x=panel[tag][128:]
        end=panel['source'][128:,1] if tag=='Interrupted' else None
        for name,parts in data.plan(r['address'],end).items():
            evaluate(lm,data.inputs(x,parts),r,name)
            print(tag,name,float(r[name].mean()),flush=True)
    info=stats(references)
    files={tag:save(out/(tag+'.npz'),r,verify) for tag,r in references.items()}
    info.update(setup=digest(path),files=files)
    print(info['outcomes'],info['ci'])
    if verify:
        assert info==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),info)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
