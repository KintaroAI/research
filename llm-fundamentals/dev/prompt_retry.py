"""F212. Reopen raw K/V for a bounded number of explicitly requested queries."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import attention_exception as ae
import search_transfer
import search_tree as tree
import span_probe as src
from crossed import sinusoid
from crossed_graph import digest, write

names, frozen = src.names, src.frozen
SPEC=frozen.HERE.parent/'tasks/00200-prompt-retry.json'
WINDOWS={'Base':(0,0),'Ask':(0,4),'Stale':(-64,4),'First':(0,1),
         'Before':(-4,4),'Late':(1,4),'Warm':(-16,20)}
BASES=('Local','Search')
T=2048


def access(z,context,starts,size,direct=False):
    """Read at most size requested queries against this layer's original K/V."""
    if size==0:
        return context
    b,t,h,_,d=z.shape
    q,k,v=z.transpose(1,2).unbind(3)
    if direct:
        # Independent causal summation for admission only.
        result=context.clone()
        for i,begin in enumerate(starts.tolist()):
            for j in range(begin,begin+size):
                logit=(q[i,:,j,None,:].double()*k[i,:,:j+1]).sum(-1)/d**.5
                result[i,j]=(logit.softmax(-1)[...,None]*v[i,:,:j+1]).sum(1).flatten()
        return result
    pos=starts[:,None]+torch.arange(size,device=z.device)
    q=q.gather(2,pos[:,None,:,None].expand(b,h,size,d))
    valid=torch.arange(t,device=z.device)<=pos[:,:,None]
    y=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None]).transpose(1,2).flatten(2)
    return context.scatter(1,pos[:,:,None].expand_as(y),y)


def cheap(z,base):
    if base=='Local':
        return src.local_span.span(z,1)
    if base!='Search':
        raise ValueError(base)
    b,t,h,_,d=z.shape
    packed=z.transpose(0,1).flatten(1,2)
    y=ae.tile(packed,'Key')[0]
    return y.reshape(t,b,h*d).transpose(0,1)


class Reader:
    """Start signals are supplied once per story for all four continuations."""
    def __init__(self,m,base,arm,rows,direct=False):
        offset,self.size=WINDOWS[arm]
        self.model=m
        self.base=base
        self.direct=direct
        raw=[r['target']-1+offset for r in rows]
        if min(raw)<0 or max(raw)+self.size>T:
            raise ValueError('request outside stream')
        self.positions=torch.tensor(raw,device=m.embed.weight.device).repeat_interleave(4)
        self.index=0

    def __call__(self,tokens,erase=False):
        b,t=tokens.shape
        assert not erase and t==T
        pos=self.positions[self.index:self.index+b]
        self.index+=b
        assert pos.numel()==b
        model=self.model
        x=model.embed(tokens)+sinusoid(model.width,tokens.device)[:t]
        for layer in model.layers:
            z=layer.qkv(layer.norm1(x)).unflatten(-1,(-1,3,64))
            y=access(z,cheap(z,self.base),pos,self.size,self.direct)
            x=x+layer.out(y)
            x=x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))
        return F.linear(model.norm(x),model.embed.weight)


def routine(base,t):
    """Per layer/head. Include padded search visits separately from attention."""
    if base=='Local':
        rec=src.local_span.cost(t,1)
        return dict(legal=rec['causal_slots'],allocated=rec['rectangle_per_head'],visited=0,rank_slots=0)
    if t%128 or t&(t-1):
        raise ValueError('this accounting requires a dyadic window')
    x=torch.zeros(1,t,1)
    anchors=torch.arange(0,t,32)
    levels=tree.build(x,x)
    route=tree.descend(x[:,::32],levels,tree.local_start(anchors))
    legal=src.local_span.cost(t,1)['causal_slots']+int((route.winners>=0).sum())*32*32
    allocated=t*(256+4*32)
    for node,ix in route.rejected:
        legal+=int((ix>=0).sum())*16*32
        allocated+=ix.numel()*16*32
    capacity=0
    rank=0
    for _ in levels:
        rank+=(capacity*2+1)*len(anchors)
        capacity=min(4,capacity*2+1)
    return dict(legal=legal,allocated=allocated,visited=int(route.visits.sum()),rank_slots=rank)


def extra(arm,rows):
    offset,size=WINDOWS[arm]
    reads=[sum(range(r['target']+offset,r['target']+offset+size)) for r in rows]
    return dict(legal=np.mean(reads).item(),allocated=size*T)


def bind(cache,archive,prior,recall):
    meta,past,cases,_,_=src.bind(cache,archive,prior,recall)
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta['probe_spec']=meta['spec_sha256']
    meta['spec_sha256']=digest(SPEC)
    meta['code'].update(frozen.sources('prompt_retry','attention_exception','search_tree',
                                        'search_reader','search_transfer','attention_tiles'))
    return meta,past,cases


def admission(archive,past,cases):
    rows,ids=cases
    small=rows[:2]
    tokens=ids[:2].flatten(0,2).cuda().long()
    idx=torch.arange(8,device='cuda')[:,None]
    target=torch.tensor([r['target'] for r in small],device='cuda').repeat_interleave(4)[:,None]
    edits=(torch.arange(T,device='cuda')[None,:]>=target)
    mismatch=0
    differences=[]
    pilots=[]
    for s in names.SEEDS:
        m=frozen.frozen(archive,s)
        dense=names.probe.score(m,rows,ids)
        previous=np.array(past['fits'][f'Dense-{s}']['scores'])[256:512]
        mismatch+=int(np.sum(src.pairs(dense)!=src.pairs(previous)))
        reference=search_transfer.forward(m,tokens[0],'Key')
        check=Reader(m,'Search','Base',small)(tokens)
        differences.append([abs(dense-previous).max(),src.pairs(dense[:128]).sum(),
                            float((check[0]-reference).abs().max())])
        for base in BASES:
            for arm in WINDOWS:
                def forward(data,direct=False):
                    return Reader(m,base,arm,small,direct)(data)
                z=forward(tokens)
                direct=forward(tokens,True)
                late=forward(torch.where(edits,(tokens+99)%256,tokens))
                future=float((z[idx,target-1]-late[idx,target-1]).abs().max())
                a=names.probe.score(Reader(m,base,arm,small),small,ids[:2])
                b=names.audit.log_scores(Reader(m,base,arm,small),small,ids[:2].numpy(),False,'cuda')
                pilots.append([future,float((direct-z).abs().max()),abs(a-b).max()])
    delta,both,native=np.array(differences).T
    causal,ref,score=np.max(pilots,axis=0)
    spec=frozen.load(SPEC)
    obs=[(mismatch,512),(delta.max(),512),(both.min(),2),(native.max(),2),
         (causal,28),(ref,28),(score,28)]
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]


def decision(results):
    draws=np.random.default_rng(212).integers(0,128,(5000,128))
    starts={}
    for s,r in results.items():
        def hits(label):
            return src.pairs(np.asarray(r[label]['scores'])[:128])
        def compare(base):
            win=hits(base+'Ask')
            stats=dict(fraction=float(win.sum()/hits('Dense').sum()))
            for control in ('Base','Stale'):
                margin=win-hits(base+control)
                stats[control]=dict(mean=float(margin.mean()),low=int((margin<0).sum()),
                                    high=int((margin>0).sum()),
                                    ci=np.percentile(margin[draws].mean(1),[2.5,97.5]).tolist())
            stats['pass']=stats['fraction']>=.8 and min(stats[k]['ci'][0] for k in ('Base','Stale'))>0
            return stats
        starts[s]={base:compare(base) for base in BASES}
    return dict(starts=starts,decision='success' if all(v['Search']['pass'] for v in starts.values()) else 'negative')


@torch.inference_mode()
def main(mode,out,cache,archive,prior,recall):
    if not __debug__:
        raise RuntimeError('checks required')
    meta,past,cases=bind(cache,archive,prior,recall)
    rows,ids=cases
    out.mkdir(exist_ok=True,parents=True)
    gate=out/'setup.json'
    if mode=='preflight':
        obs=admission(archive,past,cases)
        print(obs)
        write(gate,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    assert all(frozen.load(gate)[k]==v for k,v in meta.items())
    replay=mode=='verify'
    saved=frozen.load(out/'scores.json') if replay else None
    results={}
    for s in names.SEEDS:
        m=frozen.frozen(archive,s)
        records=results[str(s)]={}
        for base,arm in [('','Dense')]+[(b,a) for b in BASES for a in WINDOWS]:
            label=base+arm
            def make(r):
                return Reader(m,base,arm,r) if base else m
            if replay:
                rec=saved['results'][str(s)][label]
                raw=np.array(rec['scores'])
                ref=names.audit.log_scores(make(rows),rows,ids.numpy(),False,'cuda')
                np.testing.assert_allclose(raw,ref,atol=1e-6,rtol=0)
                timing=rec['timing']
            else:
                names.probe.score(make(rows[:2]),rows[:2],ids[:2])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                raw=names.probe.score(make(rows),rows,ids)
                torch.cuda.synchronize()
                timing=dict(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            assert np.isfinite(raw).all()
            item=dict(medium=names.measure(raw[:128],rows[:128]),far=names.measure(raw[128:],rows[128:]),
                      scores=raw.tolist(),timing=timing)
            records[label]=item
            print(s,label,item['medium']['both'],item['far']['both'],round(timing['seconds'],3),flush=True)
    work=dict(regular={b:routine(b,T) for b in BASES},retry={a:extra(a,rows) for a in WINDOWS})
    result=dict(results=results,setup=digest(gate),work=work,summary=decision(results))
    if replay:
        assert result==saved
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(mode,result['summary']['decision'])


if __name__=='__main__':
    with names.normalized(capacity=T):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
