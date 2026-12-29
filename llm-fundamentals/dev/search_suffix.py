"""F187. Restore a causal suffix on F186 states, with paid selective retries."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right

from crossed import sinusoid
from crossed_graph import digest, write
import search_bind as base
import search_last as last
import search_lookup as lookup
import search_records as records
import search_routes as audit
import search_shift as shift

SPEC=audit.HERE.parent/'tasks/00175-search-suffix.json'
LENGTHS=(1,2,4,8,16,32,128,512,1024,2048)
RETRIES=(1,2,32,2048)
ARMS=tuple(map(str,LENGTHS))+('Skip',)


def bind(archive,prior,old):
    assert audit.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    data,meta=lookup.bind(archive,prior)
    previous=audit.load(old/'verified.json')
    assert previous['setup']==digest(old/'setup.json')
    assert all(audit.load(old/'setup.json')[k]==v for k,v in meta.items())
    for key,probes in previous['results'].items():
        for name,r in probes.items():
            assert digest(old/f'{key}-{name}.npz')==r['sha']
    return data,dict(spec_sha256=digest(SPEC),base=meta,prior=digest(old/'verified.json'),
                     code=digest(Path(__file__)))


def positions(name,t):
    if name=='Skip':
        return [t-3,t-1]
    n=int(name)
    if not 1<=n<=t:
        raise ValueError('invalid suffix')
    return list(range(t-n,t))


def cost(n,t=2048):
    return sum(i+1 for i in positions(n,t))


def exact(q,k,v,idx,skip=False,reference=False):
    """B,H,queries,D. Keys and values span the whole sequence."""
    t=k.shape[-2]
    if reference:
        z=q.double() @ k.double().transpose(-1,-2)/np.sqrt(q.shape[-1])
        ok=torch.arange(t,device=k.device)<=idx[:,None]
        return (z.masked_fill(~ok,-torch.inf).softmax(-1)@v.double()).to(q.dtype)
    if skip:
        bias=torch.arange(t,device=k.device)<=idx[:,None]
        return F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
    if len(idx)==t:
        return F.scaled_dot_product_attention(q,k,v,is_causal=True)
    return F.scaled_dot_product_attention(q,k,v,attn_mask=causal_lower_right(len(idx),t))


def restore(model,x,cache,name,reference=False,all_rows=False):
    b,t=x.shape
    idx=torch.tensor(positions(name,t),device=x.device)
    n=len(idx)
    # The shift needs the preceding token, even when exactly one query is restored.
    state=(model.embed(x)+sinusoid(model.width,x.device)[:t]).index_select(1,idx)
    for layer,(z,_) in zip(model.layers,cache,strict=True):
        own=layer.qkv(layer.norm1(state)).view(b,n,4,3,64)
        q=own[:,:,:,0].transpose(1,2)
        old=z[:,:,1:].view(t,b,4,2,64).transpose(0,1)
        if name=='Skip':
            kv=old.index_copy(1,idx,own[:,:,:,1:])
        else:
            kv=torch.cat([old[:,:t-n],own[:,:,:,1:]],1)
        k,v=kv.transpose(1,2).unbind(3)
        y=exact(q,k,v,idx,name=='Skip',reference)
        state=last.residual(layer,state,y.transpose(1,2).reshape(b,n,256))
    return last.logits(model,state if all_rows else state[:,-1])


def preflight(archive,prior):
    x=base.array(records.probe(184002)[:4,:-1])
    checks=[]
    for seed in base.SEEDS:
        m=shift.restore(prior,archive,seed)
        cache,initial,_=last.prefix(m,x)
        one=restore(m,x,cache,'1')
        full=restore(m,x,cache,'2048')
        ref1=last.last(m,x,cache,initial,'AllFinal')[0]
        ref=m(x,last=True)
        worst=0.
        for n in ('2','32','Skip'):
            y=restore(m,x,cache,n,all_rows=True)
            other=restore(m,x,cache,n,reference=True,all_rows=True)
            worst=max(worst,float(abs(y-other).max()))
        y=restore(m,x,cache,'32',all_rows=True)
        changed=x.clone()
        changed[:,-2:]=255-x[:,-2:]
        new=restore(m,changed,last.prefix(m,changed)[0],'32',all_rows=True)
        delta=abs(y-new)
        detail=(float(delta[:,-2:].max()),float(abs(one-ref1).max()),
                float(abs(full-ref).max()),worst,float(delta[:,:-2].max()))
        print(seed,'edit, one, full, reference, future',detail,flush=True)
        checks.append(detail)
    edit,one,full,ref,future=np.asarray(checks).T
    assert edit.min()>.0001 and max(one.max(),full.max(),ref.max())<=.0002 and future.max()<=.0001
    vals=[(0,4),(edit.min(),2),(one.max(),8),(full.max(),8),(ref.max(),24),(future.max(),2)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
        for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]


def stopping(logits):
    """Return at the first confident answer. Each row uses only its own available attempts."""
    chosen=np.full(len(logits),len(RETRIES)-1,dtype=np.int64)
    pending=np.arange(len(logits))
    for j in range(len(RETRIES)-1):
        z=logits[pending,j].astype(np.float64)
        if not np.isfinite(z).all():
            raise ValueError('invalid logits')
        enough=1/np.exp(z-z.max(-1,keepdims=True)).sum(-1)>=.99
        chosen[pending[enough]]=j
        pending=pending[~enough]
    return chosen


def controller(z,labels):
    attempts=np.stack([z[str(n)] for n in RETRIES],axis=1)
    idx=stopping(attempts)
    rows=np.arange(len(idx))
    answer=attempts[rows,idx]
    rng=np.random.default_rng(187)
    levels=np.stack([rng.permutation(idx) for _ in range(500)])
    correct=attempts.argmax(-1)[rows,levels]==labels[None,:,2]
    hits=correct.sum(-1)
    whole=correct.reshape(500,-1,4).all(-1).sum(-1)
    costs=np.cumsum(list(map(cost,RETRIES)))
    return dict(lookup.summarize(answer,labels),paid=float(costs[idx].mean()),
                counts=np.bincount(idx,minlength=4).tolist(),depth=idx.tolist(),
                confident_errors=int(((answer.argmax(-1)!=labels[:,2])&(idx<3)).sum()),
                random_hits=float(hits.mean()),random_groups=float(whole.mean()))


def trial(out,m,seed,old,label,x,verify):
    results={n:[] for n in ARMS}
    for batch in base.array(x[:,:-1]).split(8):
        cache=last.prefix(m,batch)[0]
        for name in ARMS:
            results[name].append(restore(m,batch,cache,name))
    scores={n:torch.cat(parts).cpu().numpy() for n,parts in results.items()}
    assert all(np.isfinite(z).all() for z in scores.values())
    with np.load(old/f'{seed}-{label}.npz') as r:
        for n,prior in [('1','AllFinal'),('2048','Full')]:
            np.testing.assert_array_equal(scores[n].argmax(1),r[prior].argmax(1))
    f=out/f'{seed}-{label}.npz'
    if verify:
        with np.load(f) as r:
            for n,z in scores.items():
                np.testing.assert_array_equal(z,r[n])
    else:
        np.savez(f,**scores)
    y=records.parse(x)
    measured={}
    prev=None
    for name,z in scores.items():
        ok=z.argmax(-1)==y[:,2]
        rec=lookup.summarize(z,y)
        lost=int((prev & ~ok).sum()) if prev is not None and name!='Skip' else None
        measured[name]=dict(rec,paid=cost(name),lost=lost)
        prev=ok
    policy=controller(scores,y)
    print(seed,label,[(n,k['correct'],k['whole']) for n,k in measured.items()],
          'adaptive',policy['correct'],policy['whole'],policy['counts'],round(policy['paid']),flush=True)
    return dict(arms=measured,policy=policy,sha=digest(f))


def decision(results):
    valid={s:[n for n in LENGTHS if all(r['arms'][str(n)]['passed'] for r in v.values())]
           for s,v in results.items()}
    common=sorted(set.intersection(*(set(a) for a in valid.values())))
    ok=any(n<=32 for n in common)
    partial=any(any(n<=32 for n in v) for v in valid.values())
    verdict='success' if ok else 'inconclusive' if partial else 'negative'
    return dict(qualified=valid,common=common,decision=verdict)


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
    obj=dict(setup=digest(f),results=results,**decision(results))
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],obj['common'],round(time.monotonic()-start,2),'seconds')


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]),*map(Path,sys.argv[4:]))
