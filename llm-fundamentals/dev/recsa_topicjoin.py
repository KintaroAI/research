"""F589. Transfer a frozen trigger to different stories."""
from pathlib import Path
import sys,subprocess
import numpy as np
import torch
from recsa_phase_read import read
from recsa_reconnect_read import pilot
from recsa_protected import load_data
from recsa_topicjoin_data import blocks,inputs,predict,eq,H,RULES,duplicates
from recsa_topicjoin_score import summary,results
from recsa_echo_index import compile_cpp,CODE
from recsa_mining import save
from subword_common import HERE,load,digest,write,observations,vector
SPEC=HERE.parent/'tasks/00577-recsa-topicjoin.json'
FILES=('recsa_topicjoin recsa_topicjoin_data recsa_topicjoin_score test_recsa_topicjoin audit589 audit584 audit584_model '
       'recsa_permute_data recsa_changeprice_score recsa_changeprice_model recsa_selective_gate '
       'recsa_defer_data recsa_defer_score recsa_warrant_data recsa_echo_index recsa_lookback_policy '
       'recsa_phase recsa_phase_read recsa_phase_data recsa_phase_score audit564 audit569 '
       'audit574 audit575 audit558 recsa_nested_mix').split()


def preflight(lm,loc,panel,layout,lib,text,model):
    from test_recsa_topicjoin import tests
    tests()
    quality=pilot(lm,panel)
    data,_,_,_=blocks(text,layout[:32])
    end=np.full(32,512)
    x=data['Interrupted']
    r=read(lm,loc,x,end,True)
    r.update(predict(lib,r,x,model))
    other=x.copy()
    other[:,H+256:]=(other[:,H+256:]+1)%10000
    s=read(lm,loc,other,end)
    s.update(predict(lib,s,other,model))
    for k in ('Anchor','Four','Original','Never','NearVotes','FullVotes',*RULES):
        eq(r[k][:,:256],s[k][:,:256])
    eq(r['address'][:,:9],s['address'][:,:9])
    eq(r['FourCalls'][:,:9],s['FourCalls'][:,:9])
    for k in RULES:
        eq(r[k+"Calls"][:,:9],s[k+"Calls"][:,:9])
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
    text,model,layout=inputs(root,out,cfg,mode=='preflight')
    data,phase,center,width=blocks(text,layout[32:])
    path=out/'setup.json'
    cfg.update(spec_sha256=digest(SPEC),cpp=digest(CODE),
               compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in FILES})
    lib=compile_cpp()
    if mode=='preflight':
        cfg['pilot']=preflight(lm,loc,panel,layout,lib,text,model)
        cfg["overlap"]=duplicates(root,panel,text,phase,center)
        cfg['observations']=observations(SPEC,dict(archives=(0,5),shifts=(0,768),
                                     reader=(0,128),timing=(0,32),criteria=(0,8)))
        write(path,cfg)
        print('F589 preflight passed',cfg['pilot'])
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    doc=dict(setup=digest(path),files={},table={})
    rows={}
    for tag,x in data.items():
        end=np.full(len(x),512)
        raw=read(lm,loc,x,end)
        raw.update(predict(lib,raw,x,model),end=end,phase=phase,center=center,width=width,distance=layout[32:,3])
        doc['table'][tag],rows[tag]=summary(tag,raw,phase)
        doc['files'][tag]=save(out/(tag+'.npz'),raw,verify)
        print(tag,doc['table'][tag]['Detect'],flush=True)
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
