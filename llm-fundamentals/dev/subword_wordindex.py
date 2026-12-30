"""F333. Frozen queries, bounded lookups, independent rereads and ordinary controls."""
from pathlib import Path
import sys
import time
import math
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

import audit333
import subword_recall as prior
import wordindex_panel as panel
import wordindex_probe as probe
import wordindex_score as score
from subword_common import bind,digest,load,observations,write

MODULES=sorted(set(prior.MODULES)|set(panel.code())|{
    'subword_wordindex','wordindex_probe','wordindex_score','test_subword_wordindex','audit333'})
eq=np.testing.assert_array_equal


def inputs(out,data,cache):
    p=panel.paths(data)
    src=load(out/'source.json')
    assert digest(panel.SPEC)==src['spec'] and src['code']==panel.code()
    assert src['panel']==digest(out/'panel.npz') and src['rows']==digest(out/'rows.json')
    panel.archives(data,cache)
    cfg=bind(p[257],panel.SPEC,MODULES)
    assert '4090' in cfg['device'] and torch.get_float32_matmul_precision()=='highest'
    cfg.update(f329=panel.F329,f325=panel.prev.F325,source=digest(out/'source.json'),
               f258=panel.data325.VERIFIED[258])
    lm=prior.base.reader('Dense',p[258],None,None).requires_grad_(False)
    cfg['frozen']=prior.previous.old.frozen((lm,))[0]
    assert cfg['frozen']==load(p[329]/'setup.json')['frozen']
    raw=prior.unpack(out/'panel.npz')
    lex=panel.prev.Words(*panel.prev.tables(p[257]))
    return p,cfg,lm,raw,lex


def cut(raw,pilot):
    ix=slice(None,panel.PILOT) if pilot else slice(panel.PILOT,None)
    return probe.cuts(raw['ids'][ix],raw['origins'][ix])


def short(p):
    f=p[329]
    source=prior.unpack(f/'panel.npz')
    h,y,addr,_=prior.probe.panel(source,load(f/'rows.json'),False)
    forecast=prior.unpack(f/'forecast.npz')
    costs=prior.unpack(f/'costs.npz')['fixed']
    a=(h,y,2-addr,costs[:,::-1].copy(),forecast['interior'])
    f=p[325]
    data=prior.unpack(f/'panel.npz')
    hist,_,labels,cue=prior.fixed.fold(load(f/'rows.json'),data,False)
    bank=[]
    for k in reversed(prior.probe.FIXED):
        rec=prior.unpack(f/('results-'+k+'.npz'))
        bank.append(rec['names'].reshape(-1,2))
    b=(hist[-768:],labels.ravel(),2-cue//64,np.stack(bank,axis=1),forecast['transfer'][-768:])
    return a,b


def take(h,age):
    """Zero is the latest 64-ID record. The suffix always stays visible."""
    n=len(h)
    assert age.shape==(n,) and age.min()>=0 and age.max()<(h.shape[1]-96)//64
    offsets=h.shape[1]-160-64*age.astype('i8')
    x=h[np.arange(n)[:,None],offsets[:,None]+np.arange(64)]
    return np.concatenate((x,h[:,-96:]),axis=1)


def measure(lm,history,y):
    """One next ID per example. Do not pass it into the reader."""
    assert len(y)==len(history) and len(y)%32==0
    xs=prior.previous.old.gpu(history)
    label=prior.previous.old.gpu(y)
    values=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for x,t in zip(xs.split(32),label.split(32),strict=True):
            z=prior.prefix_adapter.logits(lm,None,None,x,1)[:,0].double()
            target=z.gather(1,t[:,None]).squeeze(1)
            total=torch.logsumexp(z,1)
            values.append(torch.stack((target,total),dim=1))
    pair=torch.cat(values).cpu().numpy()
    assert np.isfinite(pair).all()
    return (pair[:,1]-pair[:,0])/math.log(2),pair


def diagnostic(lm,h,y,selected):
    return measure(lm,take(h,selected),y)


def pilot(out,cfg,lm,raw,lex,ref,p,check):
    old=ref[0]
    eq(prior.forecast(lm,old[0][:32,-96:]),old[-1][:32])
    eq(prior.forecast(lm,old[0][:32,-160:]),
       prior.unpack(p[329]/'reader.npz')['fixed'][:32,2])
    h,y,origin=cut(raw,True)
    x=h[:32]
    changed=x.copy()
    changed[:,:-96]=np.roll(changed[:,:-96],1,axis=0)
    assert (x!=changed).any(1).all()
    q=prior.forecast(lm,x[:,-96:])
    eq(prior.forecast(lm,changed[:,-96:]),q)
    addr,signals,_=probe.route(x,q,lex,probe.SIZES,8)
    assert (signals['pairs'][:,0]!=signals['pairs'][:,1]).all()
    # A real mixed read includes every possible address once.
    mixed=np.arange(32)
    test=diagnostic(lm,x,y[:32],mixed)[1]
    for j in range(32):
        eq(test[j],diagnostic(lm,x,y[:32],np.full(32,j))[1][j])
    eq(take(h,np.zeros(len(h),dtype=int)),h[:,-160:])
    pos,location=probe.located(h,y,lex,origin)
    ok=location>0
    before=time.perf_counter()
    recent=measure(lm,h[:,-160:],y)[0]
    located=diagnostic(lm,h,y,location)[0]
    eq(recent[~ok],located[~ok])
    print('Pilot two passes',time.perf_counter()-before)
    won=recent-located
    n=int(ok.sum())
    gain=float(won[ok].mean()) if n else 0.
    detail=dict(recent=float(recent.mean()),located=float(located.mean()),opportunities=n,
                gain=float(won.mean()),within_gain=gain,unrelated=int((origin>=2048).sum()))
    print('Pilot',detail)
    cfg.update(pilot=detail,qualification=check)
    counts=dict(archives=(0,9),pilot=(int(check['pilot_hits']>len(h)*.01),2048),
                report=(int(check['report_hits']>65536*.01),8192),
                transfer=(0,1152),reference=(0,32),opportunities=(int(gain<.10 or n<16),max(16,n)),
                uniform=(int(detail['recent']>=math.log2(10000)),len(h)),unchanged=(0,32),
                index=(0,probe.controls()),mixed=(0,32),thresholds=(0,score.boundaries()))
    cfg['observations']=observations(panel.SPEC,counts)
    for row in cfg['observations']:
        if row['group']=='opportunities':
            row['count']=n
    assert cfg['frozen']==prior.previous.old.frozen((lm,))[0]
    write(out/'setup.json',cfg)


def sweep(lm,h,target,guard,forecast):
    """Measure every exact payload as an evaluation expense, outside the search budget."""
    scores=[]
    times=[]
    for age in range(32):
        t=time.perf_counter()
        value,pair=diagnostic(lm,h,target,np.full(len(h),age))
        scores.append(pair)
        times.append(time.perf_counter()-t)
        if age%4==0:
            print('Measured fixed age',age,'seconds',times[-1],flush=True)
    pairs=np.stack(scores,axis=1)
    assert len(guard)==len(h)
    t=time.perf_counter()
    _,mixed=diagnostic(lm,h,target,guard)
    direct=time.perf_counter()-t
    eq(mixed,pairs[np.arange(len(h)),guard])
    _,recent=measure(lm,h[:,-160:],target)
    eq(recent,pairs[:,0])
    t=time.perf_counter()
    full,facts=measure(lm,h[:,-288:],target)
    full_seconds=time.perf_counter()-t
    suffix=[]
    for i in range(0,len(h),256):
        suffix.append(prior.gold(forecast[i:i+256],target[i:i+256]))
    amounts=dict(fixed=(pairs[:,:,1]-pairs[:,:,0])/math.log(2),suffix=np.concatenate(suffix),full288=full)
    return amounts,dict(fixed=pairs,full288=facts),dict(fixed=times,selected=direct,full288=full_seconds)


def peak():
    memory=torch.cuda.max_memory_reserved()
    assert memory<8*1024**3
    print('Peak reserved tensor memory, bytes',memory)
    return memory


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    if mode=='preflight':
        check=audit333.qualify(out,data,cache)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.30)
    p,cfg,lm,raw,lex=inputs(out,data,cache)
    ref=short(p)
    if mode=='preflight':
        pilot(out,cfg,lm,raw,lex,ref,p,check)
        peak()
        return
    frozen=load(out/'setup.json')
    assert all(v['value']==0 for v in frozen.pop('observations'))
    assert frozen.pop('pilot') and frozen.pop('qualification') and cfg==frozen
    verify=mode=='verify'
    files={}
    def save(name,arrays):
        files[name]=prior.base.store(out,name,arrays,verify)
    clock={}
    h,y,origin=cut(raw,False)
    print('Natural exposures',len(h))
    raw_query=prior.previous.clock(
        'query',clock,prior.forecast,lm,h[:,-96:])
    save('forecast',dict(raw=raw_query))
    choices,logs,index_time=prior.previous.clock('all_routes',clock,probe.route,h,raw_query,lex,probe.SIZES,8)
    save('choices',choices)
    save('signals',logs)
    small=[]
    for (x,labels,truth,bank,q),tag,per in zip(ref,('conditional','paired'),(1,2),strict=True):
        addr,diag,_=probe.route(x,q,lex,(3,),per)
        save(tag+'-choices',addr)
        save(tag+'-signals',diag)
        small.append((addr,diag))
    print('Choices bound',clock,index_time)
    where,ages=probe.located(h,y,lex,origin)
    cost,facts,read_time=sweep(lm,h,y,choices['Guard'][:,-1],raw_query)
    save('reader',facts)
    save('costs',cost)
    core=score.natural(cost,choices,logs,y,origin,where,ages)
    cond=score.conditional(*small[0],ref[0][2],ref[0][3],ref[0][1])
    pairs=score.paired(*small[1],ref[1][2],ref[1][3])
    result=dict(setup=digest(out/'setup.json'),raw=files,natural=core,conditional=cond,
                paired=pairs,decision=core['decision'])
    assert cfg['frozen']==prior.previous.old.frozen((lm,))[0]
    print('Decision',core['decision'],core['vs_recent'])
    memory=peak()
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'timings.json',dict(clock=clock,index=index_time,reader=read_time,memory=memory))
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
