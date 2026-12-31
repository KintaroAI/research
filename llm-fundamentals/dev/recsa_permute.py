"""F579. Stress-test unannounced retrieval after moving a source into earlier context."""
from pathlib import Path
import sys,subprocess
import numpy as np
import torch
from recsa_phase import qualify,timeline,original,read
from recsa_protected import load_data
from recsa_permute_data import blocks,inputs,predict,eq,H
from recsa_permute_score import summary,results
from recsa_echo_index import compile_cpp,CODE
from recsa_mining import save
from subword_common import HERE,load,digest,write,observations,vector
SPEC=HERE.parent/'tasks/00567-recsa-permute.json'
FILES=('recsa_permute recsa_permute_data recsa_permute_score test_recsa_permute audit579 '
       'recsa_defer_data recsa_defer_score recsa_warrant_data recsa_echo_index recsa_lookback_policy '
       'recsa_phase recsa_phase_read recsa_phase_data recsa_phase_score audit564 audit569 '
       'audit574 audit575 audit558 recsa_nested_mix').split()


def preflight(lm,loc,panel,root,lib,text):
    from test_recsa_permute import tests
    tests()
    roads,_,_=timeline(panel,root,{})
    quality=qualify(lm,loc,panel,roads,original(root)[0])
    data,phase=blocks(text,True)
    end=np.full(32,512)
    x=data['Interrupted']
    r=read(lm,loc,x,end,True)
    r.update(predict(lib,r,x))
    other=x.copy()
    other[:,H+256:]=(other[:,H+256:]+1)%10000
    s=read(lm,loc,other,end)
    s.update(predict(lib,s,other))
    for k in ('Anchor','Four','Original','Never','NearVotes','FullVotes'):
        eq(r[k][:,:256],s[k][:,:256])
    eq(r['address'][:,:9],s['address'][:,:9])
    eq(r['FourCalls'][:,:9],s['FourCalls'][:,:9])
    return quality


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.23)
    out.mkdir(exist_ok=True,parents=True)
    lm,loc,panel,_,cfg=load_data(root/'exp_00558/001_protected',root)
    old=[vector(m) for m in (lm,loc)]
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    text=inputs(root,cfg)
    data,phase=blocks(text)
    path=out/'setup.json'
    cfg.update(spec_sha256=digest(SPEC),cpp=digest(CODE),
               compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in FILES})
    lib=compile_cpp()
    if mode=='preflight':
        cfg['pilot']=preflight(lm,loc,panel,root,lib,text)
        cfg['observations']=observations(SPEC,dict(archives=(0,5),shifts=(0,1536),
                                     reader=(0,128),timing=(0,32),criteria=(0,8)))
        write(path,cfg)
        print('F579 preflight passed',cfg['pilot'])
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    doc=dict(setup=digest(path),files={},table={})
    rows={}
    for tag,x in data.items():
        end=np.full(len(x),512)
        raw=read(lm,loc,x,end)
        raw.update(predict(lib,raw,x),end=end,phase=phase)
        doc['table'][tag],rows[tag]=summary(tag,raw,phase)
        doc['files'][tag]=save(out/(tag+'.npz'),raw,verify)
        print(tag,doc['table'][tag]['Four'],flush=True)
    for model,v in zip((lm,loc),old):
        assert torch.equal(vector(model),v)
    doc['cases']=results(rows)
    print({k:(v['decision'],v['deployment']) for k,v in doc['cases'].items()})
    if verify:
        assert doc==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),doc)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
