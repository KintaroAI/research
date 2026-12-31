"""F567. Frozen reader on uninterrupted open text, with matched non-retrieval prompts."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,load,write,digest,observations
from recsa_mining import save
from recsa_protected import load_data
from recsa_phase import qualify
from recsa_phase_data import original,timeline,times,prompt
from recsa_phase_read import read
from recsa_lookback_policy import issue
from recsa_reconnect_read import evaluate
from recsa_tape_data import SIZES,streams,windows
from recsa_tape_score import measures

SPEC=HERE.parent/'tasks/00555-recsa-tape.json'
CODE=('recsa_tape recsa_tape_data recsa_tape_score recsa_phase recsa_phase_read recsa_phase_data '
      'test_recsa_tape audit567 recsa_lookback_policy audit564 audit558 subword_recheck').split()


def alternative(x,end,at,name):
    if name=='Adjacent':
        return prompt(x,end,160)
    left=(np.clip(at//8*8-60,0,15616)+7808)%15617
    rows=np.arange(len(x))[:,None,None]
    passage=x[rows,left[:,:,None]+np.arange(128)]
    tail=x[rows,times(end)[:,:,None]+np.arange(-32,32)]
    return np.concatenate([passage,tail],2).reshape(-1,192)


def study(lm,loc,x,check=False):
    end=np.full(len(x),512)
    r=read(lm,loc,x,end,check)
    r['end']=end
    np.testing.assert_array_equal(x[:,-512:],r['target'])
    for k in ('Displaced','Adjacent'):
        raw=k+'Read'
        evaluate(lm,alternative(x,end,r['address'],k),r,raw)
        r[k]=issue(r['Local'],r['Local96'],r[raw],r['History_calls'])
    return r


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.21)
    out.mkdir(parents=True,exist_ok=True)
    base=root/'exp_00558/001_protected'
    lm,loc,panel,_,cfg=load_data(base,root)
    tapes,cfg['streams']=streams(root,mode!='run')
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg.update(spec_sha256=digest(SPEC),f558=digest(base/'verified.json'))
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    path=out/'setup.json'
    if mode=='preflight':
        from test_recsa_tape import tests
        tests()
        roads,_,_=timeline(panel,root,{})
        cfg['pilot']=qualify(lm,loc,panel,roads,original(root)[0])
        for tag,x in tapes.items():
            assert windows(x,SIZES[tag]).shape==(SIZES[tag],16385)
            r=study(lm,loc,windows(x,32,16384),True)
            assert np.isfinite(r['History']).all()
            assert (r['History']-r['Local512']).mean(1).max()<.005
            print('Pilot',tag,r['Local512'].mean(),r['History'].mean())
        cfg['observations']=observations(SPEC,dict(bindings=(0,3),sequence=(0,2752),
                                    capability=(0,128),pilot=(0,64),gate=(0,10)))
        write(path,cfg)
        print('F567 qualification complete',cfg['streams']['training_repeats'])
        return
    prior=load(path)
    if mode=='run':
        cfg['streams']['training_repeats']=prior['streams']['training_repeats']
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    scores=dict(setup=digest(path),files={},results={})
    for tag,n in SIZES.items():
        print('Reading',tag,flush=True)
        r=study(lm,loc,windows(tapes[tag],n))
        scores['files'][tag]=save(out/(tag+'.npz'),r,verify)
        result=measures(tag,r,cfg['streams']['bytes'][tag])
        scores['results'][tag]=result
        print(tag,result['decisions'],result['ci'],flush=True)
    if verify:
        assert scores==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),scores)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
