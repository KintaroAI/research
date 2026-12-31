"""F525. Predict when to open the short read without supplied questions."""
from pathlib import Path
import sys
import torch
import numpy as np
from recsa_eval import load_reader
from recsa_bands import forward
import recsa_caller as net
from recsa_call_metrics import extract,summarize,hits,PANELS
from subword_common import HERE,load,digest,stream,observations,vector,write

SPEC=HERE.parent/'tasks/00513-recsa-call.json'
MODS=['recsa_call','recsa_caller','recsa_call_metrics','test_recsa_call','audit525']
PINS={'257':'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
      '441':'89ab7cd03524cc1a06340179ea746c1c794cf0bfd09364606a2eb2442d4ccd31',
      '516':'0eab34d2475ce80d8663497fc1c8a9b432238866c9e01aff6ed2278e13287d3d',
      '521':'e1efe1e4c066bfda16a1a6dcab56a9080e106ae69a55577bff8040d54e9bea9c'}
eq=np.testing.assert_array_equal


def bind(data):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    corpus=data/'exp_00257/001_corpus'
    locator=data/'exp_00441/001_locate'
    pairs=data/'exp_00516/001_transferage'
    cases=data/'exp_00521/001_trigger'
    check=data/'exp_00435/001_length/DenseLong-16384.pt'
    cfg=dict(spec_sha256=digest(SPEC),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
             numpy=np.__version__,files=PINS,code={k:digest(HERE/(k+'.py')) for k in MODS})
    for key,path in zip(PINS,[corpus,locator,pairs,cases]):
        assert digest(path/'verified.json')==digest(path/'scores.json')==PINS[key]
        score=load(path/'verified.json')
        assert score['setup']==digest(path/'setup.json')
        if path==corpus:
            for name in ('train','report'):
                assert digest(path/(name+'.bin'))==score['splits'][name]['sha']
        else:
            assert digest(path/'outputs.npz')==score['raw']
    info=load(cases/'setup.json')
    for key,h in info['code'].items():
        assert digest(HERE/(key+'.py'))==h
        cfg['code'][key]=h
    assert cfg['device']==info['device'] and digest(check)==info['checkpoint']
    weight=locator/'lookup-8192.pt'
    assert load(locator/'verified.json')['training']['weights'][-1]==digest(weight)
    assert load(locator/'setup.json')['pairs']==digest(locator/'pairs.npz')
    table=torch.load(weight,map_location='cpu',weights_only=True)['words']
    with np.load(locator/'pairs.npz') as x:
        samples,rows,order=net.inputs(corpus,x['pairs'],x['labels'])
    return cfg,corpus,table,samples,rows,order,pairs,cases,check


def windows(x):
    assert x.shape[1]==16384
    return x[:,np.arange(16256,16384)[:,None]+np.arange(-31,1)]


def probes(corpus,pairs,cases):
    text=stream(corpus,'report')[:120*16385].reshape(120,-1)
    query={'ordinary':windows(text[:,:16384])}
    with np.load(pairs/'outputs.npz') as old, np.load(cases/'outputs.npz') as src:
        r={k:src[k] for k in ('flag','target','tgt','work','absent')}
        eq(r['target'],text[:,-128:])
        eq(r['tgt'],old['tgt'])
        for c in PANELS:
            if c=='ordinary':
                t=r['target'][:,:,None]
            else:
                x,q=old[c+'_ids'],old[c+'_q']
                ids=q[:,None,None]+np.arange(-31,1)
                query[c]=np.take_along_axis(x,ids,2)
                t=np.repeat(r['tgt'][:,None],2,axis=1)
                for j in range(384):
                    eq(query[c][j],x[j,:,q[j]-31:q[j]+1])
            r.update({c+'_'+k:v for k,v in extract(src[c],r['flag'],t).items()})
            if c!='ordinary':
                for z,key in enumerate(('Age4','Group')):
                    eq(r[c+'_first'][:,:,z],old[c+key+'_first'])
                    np.testing.assert_allclose(r[c+'_log'][:,:,2*z:2*z+2],old[c+key+'_scores'],rtol=0,atol=1e-11)
    assert r['flag'][r['target']].sum()==588 and r['absent'].sum()==90
    return query,r


@torch.no_grad()
def calibration(model,ckpt,corpus,r):
    text=stream(corpus,'train')[net.CAL:net.CAL+128*16384].reshape(128,-1)
    r['cal_learned']=net.predict(model,windows(text))
    reader=load_reader(ckpt)
    idx=torch.as_tensor(r['flag'],device='cuda')
    masses=[]
    for batch in np.array_split(text,32):
        ids=torch.as_tensor(batch.astype('i8'),device='cuda')
        z=forward(reader,ids,'Age4')[:,-128:]
        masses.append(z.double().softmax(2)[:,:,idx].sum(2))
    r['cal_mass']=torch.cat(masses).cpu().numpy()


def qualify(table,samples,order,queries,r):
    from test_recsa_call import tests
    tests()
    model=net.fresh(table)
    old=net.predict(model,queries['Gap'])
    eq(old[:,0],old[:,1])
    before=vector(model)
    net.update(model,net.optimizer(model),torch.as_tensor(samples.astype('i4'),device='cuda'),
               torch.as_tensor(order[0],device='cuda'),1.e-5)
    assert not torch.equal(before,vector(model)) and torch.equal(table,model.table.cpu())
    for c in ('Gap','Lead'):
        s,t=hits(r,c,r['tgt'],np.full((384,2),c=='Gap'))
        assert (s.sum(),t.all(1).sum())==((88,31) if c=='Gap' else (295,154))
    assert hits(r,'Gap',r['tgt'],r['Gap_mass']>=.10)[0].sum()==52
    return observations(SPEC,dict(archives=(0,4),data=(0,len(samples)-7*net.N-net.VALID),
                         words=(0,588),paired=(0,768),isolation=(0,2),verdict=(0,5)))


def main(mode,out,data):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.28)
    cfg,corpus,table,x,rows,order,pairs,cases,check=bind(data)
    queries,r=probes(corpus,pairs,cases)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'setup.json'
    if mode=='preflight':
        cfg['observations']=qualify(table,x,order,queries,r)
        write(path,cfg)
        print('F521 replay, sampling, isolation, optimizer and cutoff tests passed')
        return
    setup=load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and not any(o['value'] for o in setup['observations'])
    verify=mode=='verify'
    model,v=net.fit(table,x,order,out,verify)
    r.update(rows=rows,order=order,validation=v)
    calibration(model,check,corpus,r)
    for c,ids in queries.items():
        r[c+'_learned']=net.predict(model,ids)
    raw=out/'outputs.npz'
    if verify:
        with np.load(raw) as f:
            assert set(f)==set(r)
            for k,val in r.items():
                eq(val,f[k],strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f,**r)
    result=summarize(r)
    print(result,flush=True)
    files=['training.npy']+[f'caller-{j}.pt' for j in net.CHECKS]
    write(out/('verified.json' if verify else 'scores.json'),dict(result,raw=digest(raw),
           setup=digest(path),fit={key:digest(out/key) for key in files}))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
