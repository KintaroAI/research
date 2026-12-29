"""F210. Is an exact longer view at one layer enough for paired recall?"""
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right

import crossed
import local_span
import tree_recall as names
import search_routes as frozen
from crossed_graph import digest, write

SPEC = frozen.HERE.parent/'tasks/00198-span-probe.json'
WIDE = tuple(f'Wide{i}' for i in range(1,5))
ARMS = ('Dense','All1','All2','All4','All8',*WIDE,*(f'Far{i}' for i in range(1,5)))
BLOCK = crossed.BLOCK
LAGS = (8,7,6,1,0)


def far(z):
    """Distant control with no padding or full-length mask."""
    b,t,h,_,d = z.shape
    if t % BLOCK:
        raise ValueError('expected complete blocks')
    m = t//BLOCK
    x = z.reshape(b,m,BLOCK,h,3,d)
    parts = []
    for first,end in ((0,1),(1,6),(6,7),(7,8),(8,m)):
        if first>=m:
            break
        length = min(end,m)-first
        indexes = [i for i in LAGS if i<=first]
        q = x[:,first:first+length,:,:,0].flatten(0,1).transpose(1,2)
        kv = torch.cat([x[:,first-i:first-i+length,:,:,1:] for i in indexes],2)
        k,v = kv.flatten(0,1).transpose(1,2).unbind(3)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=causal_lower_right(BLOCK,k.size(2)))
        parts.append(y.transpose(1,2).reshape(b,length*BLOCK,h*d))
    return torch.cat(parts,dim=1)


def widths(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=='Dense':
        return [None]*4
    if arm.startswith('All'):
        return [int(arm[-1])]*4
    w=[1]*4
    w[int(arm[-1])-1]='far' if arm.startswith('Far') else 4
    return w


def slots(arm,t):
    if t%BLOCK:
        raise ValueError(t)
    def rows(w):
        if w is None:
            return t*(t+1)//2
        if w=='far':
            return t*(BLOCK+1)//2 + sum(max(0,t-i*BLOCK)*BLOCK for i in LAGS[:-1])
        return local_span.cost(t,w)['causal_slots']
    return sum(map(rows,widths(arm)))


def layer(self,x,kind):
    assert kind=='dense'
    z=self.qkv(self.norm1(x)).unflatten(-1,(-1,3,crossed.HEAD))
    context=far(z) if self.access=='far' else local_span.span(z,self.access)
    x=x+self.out(context)
    return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(model,arm):
    assert model.kind=='dense' and len(model.layers)==4
    for block,w in zip(model.layers,widths(arm),strict=True):
        block.access=w
        block.forward=MethodType(crossed.Layer.forward if w is None else layer,block)
    return model


def pairs(raw):
    return ((raw[:,0,0]>raw[:,0,1]) & (raw[:,1,1]>raw[:,1,0])).astype(np.int32)


def compare(rows):
    seed=rows['1461']
    choice=max(WIDE,key=lambda a:(seed[a]['medium']['both'],a))
    draws=np.random.default_rng(210).integers(0,128,size=(5000,128))
    results={}
    for s,data in rows.items():
        def hits(a):
            return pairs(np.array(data[a]['scores'])[:128])
        def gain(a,b):
            diff=hits(a)-hits(b)
            return dict(mean=float(diff.mean()),ci=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist())
        evidence={}
        for a in WIDE:
            evidence[a]=dict(rate=float(hits(a).sum()/hits('Dense').sum()),
                local=gain(a,'All1'),far=gain(a,'Far'+a[-1]))
        focus=evidence[choice]
        ok=focus['rate']>=.8 and min(focus[k]['ci'][0] for k in ('local','far'))>0
        results[s]=dict(gains=evidence,passed=bool(ok),flags=[a for a,v in data.items()
                        if v['text']['bpb']>data['Dense']['text']['bpb']+.02])
    return dict(choice=choice,starts=results,decision='success' if all(r['passed'] for r in results.values()) else 'negative')


def bind(cache,archive,prior,recall):
    names.probe.configure()
    assert torch.cuda.device_count()==1
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    info=frozen.load(recall/'setup.json')
    past=frozen.load(recall/'verified.json')
    assert past['setup']==digest(recall/'setup.json') and info['inputs']==names.INPUT
    assert info['code']==frozen.sources(*info['code'])
    with names.normalized(capacity=8192):
        rows,x=names.fixtures(prior)
    assert all(r['target']+4<=2048 for r in rows[256:])
    report=frozen.inputs(cache,archive,'report')[256*8192:288*8192+1]
    specs=dict(spec_sha256=digest(SPEC),recall=digest(recall/'verified.json'),inputs=names.INPUT,
        report=frozen.STREAM['report'],weights={str(s):v for s,v in frozen.WEIGHTS.items()},
        code=frozen.sources(*info['code'],'span_probe','local_span','search_routes'),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    cases=rows[256:512],x[256:512,:,:,:2048].contiguous()
    pilot=rows[512:514],x[512:514,:,:,:2048].contiguous()
    return specs,past,cases,pilot,torch.tensor(report,dtype=torch.long,device='cuda')


def admission(archive,past,cases,pilot):
    checks=[]
    mismatch=0
    delta=[]
    qualified=[]
    equal=[]
    for s in names.SEEDS:
        m=frozen.frozen(archive,s)
        raw=names.probe.score(m,*cases)
        saved=np.array(past['fits'][f'Dense-{s}']['scores'])[256:512]
        mismatch+=int(np.sum(pairs(raw)!=pairs(saved)))
        delta.append(float(abs(raw-saved).max()))
        qualified.append(int(pairs(raw[:128]).sum()))
        full=m(pilot[1].flatten(0,2).cuda().long())
        for a in ARMS:
            install(m,a)
            sample=names.probe.score(m,*pilot)
            diff=abs(sample-names.audit.log_scores(m,pilot[0],pilot[1].numpy(),False,'cuda')).max()
            edit=max(names.probe.future_error(m,*pilot),abs(sample-names.probe.score(m,*pilot,pad=97)).max())
            checks.append((edit,diff))
            if a in ('All1','All4'):
                z=pilot[1].flatten(0,2).cuda().long()
                end=(int(a[-1])+1)*BLOCK
                equal.append(float((m(z)[:,:end]-full[:,:end]).abs().max()))
    error,audit=np.max(checks,0)
    vals=[(mismatch,512),(max(delta),512),(min(qualified),2),(max(equal),4),(error,26),(audit,26)]
    spec=frozen.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
       for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]


def text_score(m,report,replay):
    data=report[:-1].view(32,8192)
    targets=report[1:].view_as(data)
    scores=[]
    for x,y in zip(data.split(2),targets.split(2),strict=True):
        z=m(x).double()
        if replay:
            bits=(torch.logsumexp(z,-1)-z.gather(-1,y.unsqueeze(-1)).squeeze(-1))/np.log(2.)
        else:
            bits=F.cross_entropy(z.transpose(1,2),y,reduction='none')/np.log(2.)
        scores.append(bits)
    scores=torch.cat(scores)
    assert torch.isfinite(scores).all()
    return dict(bpb=float(scores.mean()),edge=float(scores.view(-1,BLOCK)[:,:16].mean()),
                windows=scores.mean(1).tolist())


@torch.inference_mode()
def main(mode,out,cache,archive,prior,recall):
    if not __debug__:
        raise RuntimeError('checks required')
    meta,past,cases,pilot,report=bind(cache,archive,prior,recall)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'setup.json'
    if mode=='preflight':
        obs=admission(archive,past,cases,pilot)
        print(obs)
        write(path,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    assert all(frozen.load(path)[k]==v for k,v in meta.items())
    replay=mode=='verify'
    saved=frozen.load(out/'scores.json') if replay else None
    records={}
    rows,ids=cases
    for s in names.SEEDS:
        m=frozen.frozen(archive,s)
        results=records[str(s)]={}
        for a in ARMS:
            install(m,a)
            text=text_score(m,report,replay)
            if replay:
                row=saved['records'][str(s)][a]
                raw=np.asarray(row['scores'])
                ref=names.audit.log_scores(m,rows,ids.numpy(),False,'cuda')
                np.testing.assert_allclose(raw,ref,atol=1e-6,rtol=0)
                for k in text:
                    np.testing.assert_allclose(text[k],row['text'][k],atol=1e-7,rtol=0)
                text=row['text']
            else:
                raw=names.probe.score(m,rows,ids)
            assert np.isfinite(raw).all()
            if a=='All1':
                assert abs(raw[128:,0]-raw[128:,1]).max()<=1e-6
            item=dict(scores=raw.tolist(),medium=names.measure(raw[:128],rows[:128]),
                      far=names.measure(raw[128:],rows[128:]),text=text,slots=slots(a,8192))
            results[a]=item
            print(s,a,item['medium']['both'],item['far']['both'],round(text['bpb'],6),flush=True)
    summary=compare(records)
    obj=dict(setup=digest(path),records=records,summary=summary)
    if replay:
        assert saved==obj
    write(out/('verified.json' if replay else 'scores.json'),obj)
    print(summary['choice'],summary['decision'])


if __name__=='__main__':
    with names.normalized(capacity=2048):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
