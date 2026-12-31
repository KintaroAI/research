"""F560. Carry recently retrieved proposals without adding extra reader passes."""
import sys
from pathlib import Path
import numpy as np
import torch

from subword_common import HERE,digest,load,write,observations
from recsa_mining import save
from recsa_eval import load_reader
from recsa_vote_policy import ARMS,vote,issue,score
from recsa_reconnect_read import evaluate,pilot
from recsa_reconnect_data import plan,inputs,VIEWS,eq
from recsa_nested_mix import mix

SPEC=HERE.parent/'tasks/00548-recsa-vote.json'
CODE=('recsa_neighborhood recsa_vote_policy audit560 test_recsa_vote audit558 recsa_mining recsa_eval '
      'recsa_reconnect_data recsa_reconnect_read recsa_nested_mix subword_model audit257 subword_common').split()


def sources(root):
    path=root/'exp_00558/001_protected'
    setup=load(path/'setup.json')
    stats=load(path/'verified.json')
    assert stats==load(path/'scores.json') and digest(path/'setup.json')==stats['setup']
    assert stats['decision']=='success'
    assert setup['source']==digest(path/'source.json')
    assert load(path/'source.json')['panel']==digest(path/'panel.npz')
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    model=root/'exp_00435/001_length/DenseLong-16384.pt'
    assert digest(model)==setup['reader']
    views={}
    for tag,value in stats['files'].items():
        assert digest(path/(tag+'.npz'))==value
        f=dict(np.load(path/(tag+'.npz')))
        assert f['hits'].shape==(2048,4,8) and np.all(f['work']==126)
        assert np.all(np.diff(np.sort(f['hits'],axis=-1),axis=-1)>0)
        eq(f['hits'][:,:,0],f['address'])
        short=mix(f['Local96'],f['Local32'],.5,32)[0]
        f['Local']=mix(f['Local512'],short,.25,128)[0]
        cost=issue(f['Local'],f['Local96'],f['Tree']).mean()
        assert abs(cost-stats['summary'][tag]['cost']['Protected'])<1.e-11
        views[tag]=f
    eq(views['Intact']['hits'],views['Removed']['hits'])
    cfg=dict(code={k:digest(HERE/(k+'.py')) for k in CODE},spec_sha256=digest(SPEC),
             torch=str(torch.__version__),device=torch.cuda.get_device_name(),
             f558=digest(path/'verified.json'),model=digest(model))
    return load_reader(model),dict(np.load(path/'panel.npz')),views,cfg


def read(lm,rows,address):
    parts=plan(address)['Tree']
    result={}
    evaluate(lm,inputs(rows,parts),result,'Tree')
    return result


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.19)
    out.mkdir(exist_ok=True,parents=True)
    lm,panel,views,cfg=sources(root)
    setup=out/'setup.json'
    if mode=='preflight':
        from test_recsa_vote import tests
        tests()
        cfg['pilot']=pilot(lm,panel)
        for tag,f in views.items():
            check=read(lm,panel[tag][128:160],f['hits'][:32,:,0])
            for k in ['Tree','Tree_target','Tree_norm']:
                eq(check[k],f[k][:32])
        cfg['observations']=observations(SPEC,dict(archives=(0,3),reader=(0,96),
                                                  selection=(0,20),thresholds=(0,10)))
        write(setup,cfg)
        print('F560 passed all reader and vote checks',cfg['pilot'])
        return
    info=load(setup)
    assert all(info[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in info['observations'])
    verify=mode=='verify'
    raw={}
    for tag in VIEWS:
        f=views[tag]
        r=dict(Local512=f['Local512'])
        for name in ARMS:
            addr,steps=vote(f['hits'],name)
            r[name+'_address']=addr
            r[name+'_steps']=np.array(steps)
            opened=f if name=='First' else read(lm,panel[tag][128:],addr)
            for suffix in ('_target','_norm','_sequence'):
                r[name+suffix]=opened['Tree'+suffix]
            r[name]=issue(f['Local'],f['Local96'],opened['Tree'])
            print(tag,name,r[name].mean(),flush=True)
        raw[tag]=r
    stats=score(raw,panel['source'][128:])
    stats.update(files={tag:save(out/(tag+'.npz'),r,verify) for tag,r in raw.items()},
                 setup=digest(setup))
    print(stats['decision'],stats['ci']['Trail'])
    if verify:
        assert stats==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
