"""F516. Learned addresses at a fixed virtual age on F452's other 384 pairs."""
from pathlib import Path
import sys
import torch
import numpy as np
import recsa_relocate as prior
import recsa_transfer as examples
from recsa_deliver import address
from relocate_results import wins,gate
from subword_common import HERE,load,digest,write,observations,vector

SPEC=HERE.parent/'tasks/00504-recsa-transferage.json'
MODULES=['recsa_transferage','test_recsa_transferage','audit516']
CASES=['Gap','Lead']
ARMS=['Group','GroupOld','Scan']
eq=np.testing.assert_array_equal


def intervention(q,src,arm):
    assert arm in ARMS
    a=address(q,src,arm=='GroupOld')
    if arm!='GroupOld':
        a[:,1]=q-128
    return a


def inputs(paths):
    cfg,model,_,small=prior.sources(*paths[:-2])
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg['spec_sha256']=digest(SPEC)
    for n,f in zip([452,511],paths[-2:],strict=True):
        r=load(f/'verified.json')
        cfg['f'+str(n)]=digest(f/'verified.json')
        assert r==load(f/'scores.json') and r['setup']==digest(f/'setup.json')
        assert r['raw']==digest(f/'outputs.npz')
        for mod,h in load(f/'setup.json')['code'].items():
            assert digest(HERE/(mod+'.py'))==h
            cfg['code'][mod]=h
    cfg['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    with np.load(paths[7]/'pairs.npz') as v:
        lex={k:v[k] for k in ('labels','complete')}
    with np.load(paths[-2]/'outputs.npz') as archive:
        data={k:archive[k] for k in ['chosen','cue','q','insert','ids','text','tgt']}
        a={k:data[k] for k in ('chosen','tgt')}
        eq(a['chosen'],np.setdiff1d(np.arange(512),small['chosen']))
        for c in CASES:
            key=c+'16384'
            x,q,cue=examples.history(data,key,True)
            pos,_,_,bounds=prior.mentions.panel(x,q,lex,True)
            p=key+'_'
            eq(pos,archive[p+'positions'])
            eq(bounds,archive[p+'borders'])
            a.update({c+'_ids':x,c+'_cue':cue,c+'_q':q})
            for arm in ARMS:
                j=archive[p+('exact' if arm=='Scan' else 'tree')]
                assert np.all((j>=bounds[:-1])&(j<bounds[1:]))
                a[c+arm+'_address']=intervention(q,pos[j],arm)
                a[c+arm+'_work']=np.diff(bounds) if arm=='Scan' else archive[p+'work']
    return cfg,model,data,a


def compute(model,data,a,c,arm):
    fields=['scores','first']
    blocks=[]
    for j in range(0,384,128):
        sl=slice(j,j+128)
        if arm=='Age4':
            group={k:v[sl] for k,v in data.items()}
            result=prior.age.names(model,group,c,arm)
            for k in ('q','cue'):
                eq(result[k],a[c+'_'+k][sl])
        else:
            keys=['tgt',c+'_q',c+'_ids',c+arm+'_address',c+'Age4_first',c+'Age4_scores']
            group={k:a[k][sl] for k in keys}
            prior.measure(model,group,c,arm)
            result={k:group[c+arm+'_'+k] for k in fields}
        blocks.append(result)
    for k in fields:
        a[c+arm+'_'+k]=np.concatenate([v[k] for v in blocks])
    print(c,arm,int(wins(a[c+arm+'_scores']).sum()),flush=True)


def interval(x):
    ids=np.random.default_rng(5161).integers(384,size=(5000,384))
    return [int(x.sum()),*np.percentile(x[ids].sum(1),[2.5,97.5]).tolist()]


def summarize(a):
    result={}
    for case in CASES:
        rows=result[case]={}
        methods=['Age4',*ARMS]
        w={arm:wins(a[case+arm+'_scores']) for arm in methods}
        for arm in methods:
            p=case+arm
            right=a[p+'_first']==a['tgt']
            row=rows[arm]=dict(pairs=int(w[arm].sum()),first=int(right.sum()),
                               both=int(right.all(1).sum()),same=int((w[arm]*w['Age4']).sum()),
                               against=interval(w['Group']-w[arm]),retained=int((w['Group']*w[arm]).sum()))
            if arm!='Age4':
                src,_,slot=a[p+'_address'].T
                hit=src//8==a[case+'_cue']//8
                row.update(hits=int(hit.sum()),used=int(w[arm][hit].sum()),work=int(a[p+'_work'].sum()),
                           unchanged=int((slot<0).sum()))
    lead,gap=result['Lead'],result['Gap']
    keep=lead['Group']['same']*10>=lead['Age4']['pairs']*9
    result['decision']=gate([gap[k]['against'] for k in ['Age4','GroupOld']],keep,30)
    scan=gap['Scan']
    result['efficient']=bool(scan['pairs']>0 and 5*scan['retained']>=4*scan['pairs']
                             and gap['Group']['work']<scan['work'])
    return result


@torch.no_grad()
def main(mode,out,*paths):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.32)
    cfg,model,data,a=inputs(paths)
    frozen=vector(model)
    path=out/'setup.json'
    out.mkdir(parents=True,exist_ok=True)
    base=out/'reference.npz'
    if mode=='preflight':
        from test_recsa_transferage import qualify
        qualify(model,a)
        for c in CASES:
            compute(model,data,a,c,'Age4')
        with np.load(paths[-1]/'outputs.npz') as r:
            for k in ('scores','first'):
                eq(a['GapAge4_'+k],r['other_Age4_'+k])
            for k in ('chosen','tgt'):
                eq(a[k],r['other_'+k])
        assert wins(a['LeadAge4_scores']).sum()>=192
        assert torch.equal(frozen,vector(model))
        with base.open('xb') as f:
            np.savez(f,**{k:v for k,v in a.items() if 'Age4_' in k})
        cfg['baseline']=digest(base)
        cfg['observations']=observations(SPEC,dict(archives=(0,2),histories=(0,768),
                                  intact=(0,384),distant=(0,384),prefix=(0,2),decisions=(0,3)))
        write(path,cfg)
        print('Both placements, archived controls and suffix tests passed')
        return
    cfg['baseline']=digest(base)
    setup=load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and not any(k['value'] for k in setup['observations'])
    with np.load(base) as v:
        a.update(dict(v))
    for c in CASES:
        if mode=='verify':
            compute(model,data,a,c,'Age4')
        for arm in ARMS:
            compute(model,data,a,c,arm)
            assert torch.equal(frozen,vector(model))
    raw=out/'outputs.npz'
    if mode=='verify':
        with np.load(raw) as v:
            assert set(v.files)==set(a)
            for k,value in a.items():
                eq(value,v[k],strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f,**a)
    result=summarize(a)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(**result,raw=digest(raw),setup=digest(path)))
    print(result['decision'],result['efficient'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
