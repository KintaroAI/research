"""F558. New evaluation documents with fixed-grid search and protected short reads."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import digest,load,write,observations,vector,HERE
from recsa_mining import save
from recsa_eval import load_reader
import recsa_contstory as src
from recsa_contcheck import check
import recsa_reconnect_data as data
from recsa_reconnect_read import evaluate,pilot
from recsa_wordtrain import frozen
from recsa_protected_source import excluded,prepare
from recsa_protected_index import check_windows,lookup
from recsa_protected_score import stats

SPEC=HERE.parent/'tasks/00546-recsa-protected.json'
CODE=('recsa_protected recsa_protected_source recsa_protected_index recsa_protected_score '
      'recsa_contstory recsa_contcheck recsa_contindex recsa_wordbank recsa_wordpanel '
      'recsa_partition recsa_gridindex recsa_wordtrain recsa_locator recsa_reconnect_read '
      'recsa_reconnect_data recsa_nested_mix audit558 test_recsa_protected recsa_eval '
      'recsa_mining recsa_mentions subword_common subword_model audit257 story_corpus '
      'subword_recheck').split()


def load_data(out,root):
    checkpoint,_,_,cfg=data.sources(root)
    base=root/src.F534
    file=base/'Hard-4096.pt'
    info=load(base/'verified.json')
    assert info==load(base/'scores.json') and digest(base/'setup.json')==info['setup']
    assert digest(file)==info['training']['Hard']['weights'][-1]
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    origin=load(out/'source.json')
    assert origin['rows']==digest(out/'rows.json') and origin['panel']==digest(out/'panel.npz')
    assert origin['generator']==digest(HERE/'recsa_protected_source.py')
    assert all(origin[k]==v for k,v in src.spec(root).items())
    panel=dict(np.load(out/'panel.npz'))
    previous,old=excluded(root)
    rows=load(out/'rows.json')
    assert len(rows)==2176 and old.isdisjoint(map(bytes,panel['target']))
    assert {r['doc'] for r in rows}.isdisjoint(r['doc'] for r in previous)
    cfg.update(code={k:digest(HERE/(k+'.py')) for k in CODE},spec_sha256=digest(SPEC),
               device=torch.cuda.get_device_name(),torch=str(torch.__version__),
               source=digest(out/'source.json'),locator=digest(file),f534=digest(base/'verified.json'))
    model=frozen(root)
    weights=torch.load(file,map_location='cpu',weights_only=True)
    assert torch.equal(model.words.cpu(),weights['words'])
    model.load_state_dict(weights)
    return load_reader(checkpoint),model,panel,np.array([r['width'] for r in rows[128:]]),cfg


def qualify(out,root,panel,lm,model):
    lex=dict(np.load(root/src.F534/'lex.npz'))
    support=check(out,root,panel,lex)
    oracle=pilot(lm,panel)
    t=panel['Interrupted'][:32]
    check_windows(t)
    x=lookup(model,t,True)
    changed=t.copy()
    changed[:,-32:]=0
    y=lookup(model,changed)
    for k in x:
        data.eq(x[k],y[k])
    a=lookup(model,panel['Intact'][:32])
    b=lookup(model,panel['Removed'][:32])
    for k in a:
        data.eq(a[k],b[k])
    return dict(support=support,oracle=oracle)


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.21)
    verify=mode=='verify'
    if mode=='preflight':
        prepare(out,root)
    lm,model,panel,width,cfg=load_data(out,root)
    models=[lm,model]
    before=[vector(m) for m in models]
    path=out/'setup.json'
    if mode!='run':
        cfg['pilot']=qualify(out,root,panel,lm,model)
    if mode=='preflight':
        from test_recsa_protected import tests
        tests()
        cfg['observations']=observations(SPEC,dict(archives=(0,3),separation=(0,2176),
                        oracle=(0,128),causality=(0,32),retrieval=(0,4),estimates=(0,12)))
        print('F558 fresh pilot',cfg['pilot'])
        write(path,cfg)
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(x['value']==0 for x in prior['observations'])
    results={}
    for tag in data.VIEWS:
        x=panel[tag][128:]
        # Identical bank and visible questions imply identical choices.
        if tag=='Intact':
            other=panel['Removed'][128:]
            data.eq(other[:,:data.BANK],x[:,:data.BANK])
            data.eq(other[:,-160:],x[:,-160:])
            r=removed.copy()
        else:
            r=lookup(model,x)
            if tag=='Removed':
                removed=r.copy()
        end=panel['source'][128:,1] if tag=='Interrupted' else None
        for name,parts in data.plan(r['address'],end).items():
            evaluate(lm,data.inputs(x,parts),r,name)
            print(tag,name,float(r[name].mean()),flush=True)
        results[tag]=r
    for m,w in zip(models,before):
        assert torch.equal(vector(m),w)
    info=stats(panel,results,width)
    files={tag:save(out/(tag+'.npz'),r,verify) for tag,r in results.items()}
    info.update(setup=digest(path),files=files)
    print(info['decision'],info['ci'],info['gaps'])
    if verify:
        assert info==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),info)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
