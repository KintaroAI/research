"""F188. Preserve exceptional keys or values in time summaries at matched slot counts."""
from pathlib import Path
import sys
import time
import numpy as np
import torch

import attention_exception as ae
import search_bind as base
import search_lookup as lookup
import search_records as records
import search_routes as audit
import search_shift as shift
import search_suffix as suffix
from crossed_graph import digest, write

SPEC=audit.HERE.parent/'tasks/00176-search-exception.json'


def bind(archive,prior,old):
    assert audit.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    data,meta=suffix.bind(archive,prior,old)
    return data,dict(spec_sha256=digest(SPEC),base=meta,
       code=audit.sources('search_exception','attention_exception'))


def reference(arm,z,y,diag):
    """Reconstruct each representative from its original positions in FP64."""
    init,spans,k,v,bias=diag
    total=ref=0.
    for j in range(4):
        raw=z[:,j].double().cpu().numpy()
        q=raw[-1,0]
        parts=[[i] for i in init[j].tolist() if i>=0]
        for size,groups,picks in spans:
            for g,p in zip(groups[j].tolist(),picks[j].tolist(),strict=True):
                if g<0:
                    continue
                span=list(range(g*size,(g+1)*size))
                if arm in ('Key','Value'):
                    x=raw[span,1 if arm=='Key' else 2]
                    norm=np.linalg.norm(x-x.mean(0),axis=1)
                    assert p in span and np.isclose(norm.max(),norm[p-span[0]],atol=1e-5)
                elif arm=='Random':
                    assert p==span[ae.random_slots(len(raw),size)[g]]
                if p>=0:
                    parts.append([p])
                    span.remove(p)
                parts.append(span)
        assert sorted(i for cell in parts for i in cell)==list(range(len(z)))
        count=np.array(list(map(len,parts)))
        index=np.isfinite(bias[j].cpu().numpy())
        assert index.sum()==len(count)
        np.testing.assert_allclose(bias[j].cpu().numpy()[index],np.log(count),atol=1e-6)
        actual=np.stack([k[j].cpu().numpy()[index],v[j].cpu().numpy()[index]],axis=1)
        means=np.array([raw[cell,1:].mean(0) for cell in parts])
        total=max(total,float(abs((means-actual)*count[:,None,None]).max()))
        scores=means[:,0]@q/8+np.log(count)
        p=np.exp(scores-scores.max())
        ans=(p/p.sum())@means[:,1]
        ref=max(ref,float(abs(ans-y.view(-1,64)[j].cpu().numpy()).max()))
    return total,ref


def fixtures():
    z=torch.randn(1024,4,3,64,device='cuda',generator=torch.Generator(device='cuda').manual_seed(188))
    z[:,:,1]=z[0:1,:,1].clone()
    y=z[:,:,2].cumsum(0)/torch.arange(1,1025,device='cuda')[:,None,None]
    uniform=max(float(abs(ae.tile(z,arm)[0]-y.flatten(1)).max()) for arm in ae.ARMS[2:])
    kv=torch.zeros(1,1024,2,64,device='cuda')
    kv[:,13,0]=7
    kv[:,17,1]=-7
    for arm,index in [('Key',13),('Value',17)]:
        assert ae.split(kv,32,arm)[1][0,0]==index
    return uniform


def preflight(archive,prior):
    x=base.array(records.probe(184002)[:1,:-1])
    y=x.clone()
    y[:,-13:]=255-y[:,-13:]
    vals=[]
    for seed in base.SEEDS:
        m=shift.restore(prior,archive,seed)
        for arm in ae.ARMS:
            z,_,_,details=ae.reader(m,x,arm,True)
            edit=abs(z-ae.reader(m,y,arm,True)[0])
            total,err=np.max([reference(arm,*d) for d in details],axis=0)
            vals.append((total,err,float(edit[:,:-13].max()),float(edit[:,-13:].max())))
    sums,ref,future,edit=np.array(vals).T
    same=fixtures()
    print('sum, reference, future, edit, equal',sums.max(),ref.max(),future.max(),edit.min(),same)
    assert max(sums.max(),ref.max(),future.max(),same)<=1e-4 and edit.min()>.0001
    obs=[(0,4),(0,160),(sums.max(),160),(edit.min(),10),(same,3),(0,2),(ref.max(),160),(future.max(),10)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
        for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]


def digit_positions(x):
    return np.array([[bytes(row).index(b'@'+bytes([letter]))+2 for letter in
                     (row[-2],131-int(row[-2]))] for row in x])


def trial(out,m,seed,old,name,x,verify):
    labels=records.parse(x)
    where=digit_positions(x)
    rec={}
    arrays={}
    for arm in ae.ARMS:
        pieces=[ae.reader(m,z,arm)[:3] for z in base.array(x[:,:-1]).split(8)]
        y,full,visible=[torch.cat(s).cpu().numpy() for s in zip(*pieces)]
        del pieces
        assert np.isfinite(y).all() and np.isfinite(full).all()
        if arm=='Time8':
            with np.load(old/f'{seed}-{name}.npz') as old_data:
                for ref,z in [('Shared',y),('AllFinal',full)]:
                    np.testing.assert_array_equal(z.argmax(-1),old_data[ref].argmax(-1))
        hit=np.stack([(visible==where[:,i,None,None,None]).any(-1) for i in (0,1)],-1)
        a,b=lookup.summarize(y,labels),lookup.summarize(full,labels)
        rec[arm]=dict(sparse=a,allfinal=b,rate=hit.mean((0,1,2)).tolist(),
                      per_head=hit.mean(0).tolist(),any=hit.any((1,2)).sum(0).tolist())
        arrays.update({arm:y,arm+'_final':full,arm+'_hit':hit})
        print(seed,name,arm,a['correct'],a['whole'],a['bands'],b['correct'],b['whole'],
              np.round(rec[arm]['rate'],3),flush=True)
    p=out/f'{seed}-{name}.npz'
    if verify:
        with np.load(p) as saved:
            for k,v in arrays.items():
                np.testing.assert_array_equal(saved[k],v)
    else:
        np.savez(p,**arrays)
    target=max(rec[n]['sparse']['whole'] for n in ('Time16','Random'))+10
    tests={n:rec[n]['sparse']['passed'] and rec[n]['sparse']['whole']>=target for n in ('Key','Value')}
    return dict(arms=rec,tests=tests,sha=digest(p))


@torch.inference_mode()
def main(mode,out,archive,prior,old):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    data,meta=bind(archive,prior,old)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        write(f,dict(meta,observations=preflight(archive,prior)))
        return
    verify=mode=='verify'
    assert mode in ('run','verify') and all(audit.load(f)[k]==v for k,v in meta.items())
    results={}
    for seed in base.SEEDS:
        m=shift.restore(prior,archive,seed)
        results[str(seed)]={n:trial(out,m,seed,old,n,x,verify) for n,x in data.items()}
    passes=max(sum(all(r['tests'][k] for r in runs.values()) for runs in results.values())
               for k in ('Key','Value'))
    obj=dict(setup=digest(f),results=results,decision=('negative','inconclusive','success')[passes])
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],round(time.monotonic()-start,2),'seconds')


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]),*map(Path,sys.argv[4:]))
