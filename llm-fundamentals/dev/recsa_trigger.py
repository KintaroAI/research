"""F521. A fixed causal trigger on actual full-vocabulary forecasts."""
from pathlib import Path
import sys
import numpy as np
import torch

from subword_common import HERE,digest,load,write,observations,stream,vector
import recsa_deliver as deliver
import recsa_temporary as temp
import recsa_transferage as transfer
import recsa_types as types
from recsa_trigger_scores import score,smoke

SPEC=HERE.parent/'tasks/00509-recsa-trigger.json'
MODULES=('recsa_temporary','recsa_trigger','recsa_trigger_scores','audit444','audit521','test_recsa_trigger')
F459='68dd6b311ac42eb3bf9245d569cfd677119cb6678ccec8f67c71db065549072b'
F516='0eab34d2475ce80d8663497fc1c8a9b432238866c9e01aff6ed2278e13287d3d'
eq=np.testing.assert_array_equal


def sources(paths):
    cfg,model,_,a=transfer.inputs(paths[:-2])
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg.update(spec_sha256=digest(SPEC),f459=F459,f516=F516)
    for path,sha in zip(paths[-2:],(F516,F459)):
        result=load(path/'verified.json')
        assert digest(path/'verified.json')==digest(path/'scores.json')==sha
        assert digest(path/'setup.json')==result['setup'] and digest(path/'outputs.npz')==result['raw']
        for key,h in load(path/'setup.json')['code'].items():
            assert digest(HERE/(key+'.py'))==h
            cfg['code'][key]=h
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    assert cfg['device']==load(paths[-2]/'setup.json')['device']
    with np.load(paths[-2]/'outputs.npz') as raw:
        for k in a:
            eq(a[k],raw[k])
        for c in ('Gap','Lead'):
            for name in ('Age4','Group'):
                for field in ('scores','first'):
                    k=c+name+'_'+field
                    a[k]=raw[k]
    x=stream(paths[0],'report')[:120*16385].reshape(120,16385)
    with np.load(paths[7]/'pairs.npz') as lex:
        labels=lex['labels']
    with np.load(paths[-1]/'outputs.npz') as raw:
        fields=('keys','queries','remote','slots','offsets','target')
        r={k:raw[k] for k in fields}
    eq(r['target'],x[:,types.STOP+1])
    rows=[]
    for i,(lo,hi) in enumerate(zip(r['offsets'][:-1],r['offsets'][1:])):
        row={k:r[k][lo:hi] for k in ('keys','slots')}
        row.update({k:r[k][i] for k in ('queries','remote')})
        eq(row['remote'],np.searchsorted(row['slots'],types.STOP-512,side='right'))
        rows.append(row)
    b=dict(target=r['target'],flag=labels>0,tgt=a['tgt'],
           absent=np.stack([temp.missing(y,labels,v) for y,v in zip(x,rows)]))
    assert b['flag'].sum()==404 and b['flag'][b['target']].sum()==588
    assert b['absent'].sum()>=50
    return cfg,model,x,rows,a,b


def pairs(model,a,case):
    x=temp.tensor(a[case+'_ids'].reshape(-1,16384))
    q=temp.tensor(a[case+'_q'].repeat(2))
    group=temp.tensor(a[case+'Group_address'].repeat(2,axis=0))
    tgt=temp.tensor(a['tgt'].repeat(2,axis=0))
    results=[]
    for i in range(0,len(q),4):
        s=slice(i,i+4)
        base=deliver.age.forward(model,x[s],'Age4',q[s])
        earlier=deliver.forward(model,x[s],q[s],group[s])[0]
        results.append(torch.stack([base,earlier],1))
    raw=torch.cat(results)
    for j,arm in enumerate(('Age4','Group')):
        key=case+arm
        values=raw[:,j]
        eq(values.argmax(1).cpu().numpy().reshape(384,2),a[key+'_first'])
        scores=values.double().log_softmax(1).gather(1,tgt)/np.log(2)
        np.testing.assert_allclose(scores.cpu().numpy().reshape(384,2,2),a[key+'_scores'],atol=1.e-10,rtol=0)
    print('Replayed both readers and all edits',case,flush=True)
    return raw.view(torch.int16).cpu().numpy().reshape(384,2,2,-1)


def checks(model,x,row):
    pos,work=temp.proposals(row)
    one=temp.rolling(model,x,pos)
    errors=[]
    for ix in (0,57,127):
        sl=slice(ix,ix+1)
        end=types.STOP[ix]
        n=row['remote'][ix]
        v=temp.search(row['slots'][:n],row['keys'][:n],row['queries'][sl],np.array([n]))
        eq([pos[ix],work[ix]],[v[0][0],v[1][0]])
        ids=temp.tensor(x[None,:16384].astype('i8'))
        q=temp.tensor([end])
        gold=torch.cat([deliver.age.forward(model,ids,'Age4',q),
                        deliver.forward(model,ids,q,temp.tensor(temp.places(pos)[sl]))[0]])
        eq(one[ix].argmax(1).tolist(),gold.argmax(1).tolist())
        errors.append(float((one[ix]-gold).abs().max()))
    assert max(errors)<=.25
    # Change future records as well as unseen text.
    alt=x.copy()
    alt[types.STOP[57]+1:]=(alt[types.STOP[57]+1:]+129)%10000
    diff=pos.copy()
    diff[58:]=104
    eq(temp.rolling(model,alt,diff)[:58].cpu().float(),one[:58].cpu().float())
    return errors


@torch.no_grad()
def main(mode,out,*paths):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.37)
    cfg,model,x,rows,a,b=sources(paths)
    frozen=vector(model)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'setup.json'
    ref=out/'reference.npz'
    if mode=='preflight':
        smoke()
        cfg['parallel_error']=checks(model,x[0],rows[0])
        print('Logit errors',cfg['parallel_error'],'missing',b['absent'].sum(),flush=True)
        saved={c:pairs(model,a,c) for c in ('Gap','Lead')}
        assert torch.equal(vector(model),frozen)
        with ref.open('xb') as f:
            np.savez(f,**saved)
        cfg['reference']=digest(ref)
        cfg['observations']=observations(SPEC,dict(archives=(0,2),names=(0,588),absent=(0,int(b['absent'].sum())),
                                pairs=(0,768),parallel=(0,3),prefix=(0,2),decisions=(0,5)))
        write(path,cfg)
        return
    setup=load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and setup['reference']==digest(ref)
    assert all(o['value']==0 for o in setup['observations'])
    with np.load(ref) as old:
        for c in ('Gap','Lead'):
            b[c]=old[c]
            if mode=='verify':
                eq(pairs(model,a,c),b[c])
    pos,work=np.stack([temp.proposals(row) for row in rows],1)
    outputs=[]
    for i,(text,address) in enumerate(zip(x,pos)):
        outputs.append(temp.rolling(model,text,address).view(torch.int16).cpu().numpy())
        if i%20==19:
            print(mode,i+1,flush=True)
    assert torch.equal(vector(model),frozen)
    b.update(ordinary=np.stack(outputs),pos=pos,work=work)
    raw=out/'outputs.npz'
    if mode=='verify':
        with np.load(raw) as old:
            assert set(old)==set(b)
            for k,v in b.items():
                eq(v,old[k],strict=True)
    else:
        assert mode=='run'
        with raw.open('xb') as f:
            np.savez(f,**b)
    result=score(b)
    print(result['decision'],flush=True)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(result,setup=digest(path),raw=digest(raw)))


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
