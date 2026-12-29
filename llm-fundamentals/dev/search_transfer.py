"""F189. Transfer F188 exception rules to unadapted TinyStories prediction."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import attention_exception as ae
from attention_tiles import layout
import search_tree as tree
import search_exception as previous
import search_reader as reader
import search_routes as audit
import search_tiled as tiled
from crossed_graph import digest, write

SPEC=audit.HERE.parent/'tasks/00177-search-transfer.json'
ARMS=('Full','Time8','Time16','Random','Key')
T=8192
N=32


def bind(cache,archive,old):
    assert digest(SPEC.with_suffix('.md'))==audit.load(SPEC)['plan_sha256']
    record=audit.load(old/'verified.json')
    setup=audit.load(old/'setup.json')
    assert record['setup']==digest(old/'setup.json') and record['decision']=='success'
    assert setup['code']==audit.sources(*setup['code']) and setup['spec_sha256']==digest(previous.SPEC)
    for seed,sets in record['results'].items():
        for name,rec in sets.items():
            assert digest(old/f'{seed}-{name}.npz')==rec['sha'] and rec['tests']['Key']
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision()=='highest'
    data=audit.inputs(cache,archive,'report')
    inputs=data[256*T:288*T+1]
    assert np.array_equal(inputs[1:].reshape(N,T),
                 np.stack([data[i*T+1:(i+1)*T+1] for i in range(256,288)]))
    val=audit.inputs(cache,archive)
    info=dict(spec_sha256=digest(SPEC),weights={str(k):v for k,v in audit.WEIGHTS.items()},
       prior=digest(old/'verified.json'),inputs=audit.STREAM,device=torch.cuda.get_device_name(),
       torch=str(torch.__version__),code=audit.sources('search_transfer','attention_exception',
        'attention_tiles','search_tree','search_reader','search_tiled','search_routes','crossed',
        'story_normalized','check_story_depth'))
    return info,torch.as_tensor(val[:T+1],device='cuda'),torch.as_tensor(inputs,device='cuda')


def baseline(z):
    """Use the original recursive reductions for the archived Time8 baseline.

    Construct the causal mask independently by comparing absolute positions.
    Remote summaries have table indices beyond t, are strictly in the past
    and carry the log of the number of contributing positions.
    """
    t,h,_,d=z.shape
    q,k,v=z.transpose(0,1).unbind(2)
    pos=torch.arange(t,device=z.device).reshape(-1,32)
    table,ids,logs=layout(k,v,pos[:,0],q[:,::32],8,False,4)
    key,value=tree.take(table,ids).unbind(-2)
    invalid=(ids[...,None,:]<0) | ((ids[...,None,:]<t)&(ids[...,None,:]>pos[...,None]))
    bias=logs.expand(h,t//32,32,-1).masked_fill(invalid,-torch.inf)
    y=torch.nn.functional.scaled_dot_product_attention(q.unflatten(1,(-1,32)),key,value,attn_mask=bias)
    return y.flatten(1,2).transpose(0,1).flatten(1)


def forward(model,x,name):
    if name=='Full':
        return model(x[None].long())[0]
    if name=="Time8":
        return reader.forward(model,x,name,attend=lambda z,_:baseline(z))
    return reader.forward(model,x,name,attend=lambda z,arm:ae.tile(z,arm)[0])


def preflight(archive,val):
    x=val[:-1]
    edit=x.clone()
    edit[-13:]=255-x[-13:]
    checks=[]
    for start in audit.WEIGHTS:
        model=audit.frozen(archive,start)
        assert not model.embed._forward_hooks
        for name in ARMS:
            z=forward(model,x,name)
            assert z.isfinite().all()
            base=float(reader.score(z,val[1:])[:,0].mean()) if name=='Full' else 0.
            delta=abs(z-forward(model,edit,name))
            prior=float(abs(z-tiled.predict(model,x,'Time32')).max()) if name=='Time8' else 0.
            row=(base,float(delta[-13:].max()),reader.check_score(z,val[1:]),prior,float(delta[:-13].max()))
            print(start,name,'native, edit, loss err, prior, future',row,flush=True)
            checks.append(row)
    base,edit,err,prior,future=np.array(checks).T
    assert base.max()<1 and edit.min()>.0001 and max(err.max(),prior.max(),future.max())<=.0001
    values=[(0,2),(0,N*T),(base.max(),2*T),(edit.min(),10),(err.max(),10),(prior.max(),2),(future.max(),10)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
        for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],values,strict=True)]


def trial(model,raw,out,start,arm,verify):
    path=out/f'{start}-{arm}.npy'
    forward(model,raw[:T],arm)
    torch.cuda.synchronize()
    begin=time.monotonic()
    buf=[]
    for x in raw.unfold(0,T+1,T):
        z=forward(model,x[:-1],arm)
        buf.append(reader.score(z,x[1:]))
    torch.cuda.synchronize()
    elapsed=time.monotonic()-begin
    scores=torch.stack(buf).cpu().numpy()
    if verify:
        np.testing.assert_array_equal(scores,np.load(path))
        elapsed=audit.load(out/'scores.json')['seeds'][str(start)]['arms'][arm]['seconds']
    else:
        np.save(path,scores)
    assert scores.shape==(N,T,2) and np.isfinite(scores).all()
    y=scores.astype(float)
    bpb,error=y.mean((0,1)).tolist()
    print(start,arm,round(bpb,6),round(error,6),round(elapsed,3),'s',flush=True)
    return dict(sha=digest(path),bpb=bpb,error=error,seconds=elapsed,
                rows=y.mean(1).tolist(),quarters=y.reshape(N,4,-1,2).mean((0,2)).tolist())


def decision(arms):
    scores={k:np.array(v['rows'])[:,0] for k,v in arms.items()}
    tests={k:reader.paired(v-scores['Key'],189) for k,v in scores.items() if k!='Key'}
    good=tests['Full']['gain']>=-.05 and all(tests[k]['gain']>=.005 and tests[k]['ci'][0]>0
                                                for k in ('Time16','Random'))
    return dict(arms=arms,tests=tests,passed=good)


@torch.inference_mode()
def main(mode,out,cache,archive,old):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    info,val,raw=bind(cache,archive,old)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        write(f,dict(info,observations=preflight(archive,val)))
        return
    verify=mode=='verify'
    assert mode in ('run','verify') and all(audit.load(f)[k]==v for k,v in info.items())
    seeds={}
    for start in audit.WEIGHTS:
        m=audit.frozen(archive,start)
        assert not m.embed._forward_hooks
        seeds[str(start)]=decision({n:trial(m,raw,out,start,n,verify) for n in ARMS})
    passes=sum(r['passed'] for r in seeds.values())
    obj=dict(setup=digest(f),seeds=seeds,decision=('negative','inconclusive','success')[passes])
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
