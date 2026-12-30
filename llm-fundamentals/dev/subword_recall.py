"""F329. Forecast once, search exact older IDs without the answer, then read."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

import audit329
import prefix_adapter
import recall_panel as panel
import recall_probe as probe
import subword_open as base
import subword_suffix as previous
import suffix_probe as fixed
from subword_common import bind,digest,load,observations,write

MODULES=sorted(set(previous.MODULES)|set(panel.code())|{
    'subword_recall','recall_probe','test_subword_recall','audit329'})
eq=np.testing.assert_array_equal


def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def inputs(out,data,cache):
    source=load(out/'source.json')
    assert source['spec']==digest(panel.SPEC) and source['code']==panel.code()
    assert source['panel']==digest(out/'panel.npz') and source['rows']==digest(out/'rows.json')
    panel.archives(data,cache)
    paths=panel.paths(data)
    cfg=bind(paths[257],panel.SPEC,MODULES)
    assert '4090' in cfg['device'] and torch.get_float32_matmul_precision()=='highest'
    cfg.update(source=digest(out/'source.json'),f258=panel.earlier.VERIFIED[258],f325=panel.F325)
    lm=base.reader('Dense',paths[258],None,None).requires_grad_(False)
    cfg['frozen']=previous.old.frozen((lm,))[0]
    assert cfg['frozen']==load(paths[325]/'setup.json')['frozen'][0]
    lex=panel.Words(*panel.tables(paths[257]))
    packet,rows=unpack(out/'panel.npz'),load(out/'rows.json')
    src=paths[325]
    transfer=fixed.fold(load(src/'rows.json'),unpack(src/'panel.npz'),False)
    records={k:unpack(src/('results-'+k+'.npz')) for k in probe.FIXED}
    guard=unpack(src/'addresses.npz')['Guard']
    return cfg,lm,lex,packet,rows,transfer,records,guard


def clock(table,key,fn,*args):
    assert key not in table
    torch.cuda.synchronize()
    t=time.perf_counter()
    result=fn(*args)
    torch.cuda.synchronize()
    table[key]=time.perf_counter()-t
    return result


def forecast(lm,history):
    """Cache exact BF16 logits. No candidates or next ID enter this forward pass."""
    result=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for x in previous.old.gpu(history).split(32):
            y=prefix_adapter.logits(lm,None,None,x,1)[:,0]
            assert y.dtype==torch.bfloat16 and y.shape==(len(x),10000)
            result.append(y.contiguous().view(torch.uint16))
    return torch.cat(result).cpu().numpy()


def gold(z,target):
    return -np.log2(probe.distribution(z)[np.arange(len(z)),target])


def assembled(lm,history,choice):
    x=fixed.select(*fixed.split(history),choice)
    return forecast(lm,x)


def scored(lm,history,target,raw,choices,timing):
    fixed_logits=[]
    for k in probe.FIXED:
        z=clock(timing,'read-'+k,assembled,lm,history,choices[k])
        fixed_logits.append(z)
    logits=np.stack(fixed_logits,axis=1)
    direct=clock(timing,'read-Mass',assembled,lm,history,choices['Mass'])
    eq(direct,logits[np.arange(len(history)),choices['Mass']])
    full=clock(timing,'read-Full',forecast,lm,history)
    cost=np.stack([gold(z,target) for z in fixed_logits],axis=1)
    return dict(fixed=cost,full=gold(full,target),suffix=gold(raw,target)),dict(fixed=logits,full=full)


def reference(lm,transfer,records):
    history,targets,labels,cues=transfer
    assert history.shape==(2816,288) and targets.shape==(2048,32) and labels.shape==(384,2)
    assert np.bincount(cues//64).tolist()==[128]*3
    for j,k in enumerate(probe.FIXED):
        x=np.concatenate((history[:,j*64:j*64+64],history[:,192:]),axis=1)
        eq(x,records[k]['ids'])
        y=previous.story(lm,x[:32],targets[:32])
        for f in ('cost','pred'):
            eq(y[f],records[k][f][:32])
        eq(previous.names(lm,x[2048:2112],labels[:32]),records[k]['names'][:32])
    return 32


def admission(out,cfg,lm,lex,packet,rows,transfer,records,guard,eligibility):
    reference_count=reference(lm,transfer,records)
    h,y,a,_=probe.panel(packet,rows,True)
    assert len(h)==96
    blocks,suffix=fixed.split(h)
    raw=forecast(lm,suffix)
    swapped=h.copy()
    swapped[:,:192]=np.roll(swapped[:,:192],1,axis=0)
    assert (swapped!=h).any(1).all()
    eq(raw,forecast(lm,fixed.split(swapped)[1]))
    signals,choices=probe.rank(h,raw,lex,probe.priority(len(h)),True)
    mask=signals['mask']
    assert mask.any(2).all()
    truth=np.zeros((len(h),10000))
    truth[np.arange(len(h)),y]=1
    mass,peak=probe.values(truth,blocks,mask)
    for z in (mass,peak):
        eq(z.sum(1),np.ones(len(h)))
        eq(z.argmax(1),a)
    costs,logits=scored(lm,h,y,raw,choices,{})
    eq(assembled(lm,h,a),logits['fixed'][np.arange(len(h)),a])
    gain=costs['fixed'].mean(1)-costs['fixed'][np.arange(len(h)),a]
    pilots=[float(gain[a==j].mean()) for j in (2,1,0)]
    assert np.isfinite(pilots).all()
    blind=probe.panel(packet,rows,False)[0]
    switch,pairs,_=probe.exchange(blind[:,192:],lex.surface)
    eq(np.sort(pairs.ravel()),np.arange(768))
    eq(switch[pairs],pairs[:,::-1])
    cfg.update(eligibility=eligibility,located_gain=pilots)
    counts=dict(archives=(0,9),transfer=(0,2432),reference=(0,reference_count),onehot=(0,len(h)),
                separate=(0,len(h)),exchange=(0,len(switch)),read=(0,len(h)),
                thresholds=(0,probe.threshold_checks()))
    for j,v in enumerate(pilots):
        counts['useful'+str(j)]=(int(v<.1),32)
        counts['gap'+str(j)]=(0,eligibility['counts'][j])
    cfg['observations']=observations(panel.SPEC,counts)
    assert cfg['frozen']==previous.old.frozen((lm,))[0]
    print('Pilot savings over random, by increasing gap',pilots)
    write(out/'setup.json',cfg)


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    if mode=='preflight':
        check=audit329.qualify(out,data,cache)
        return admission(out,*inputs(out,data,cache),check)
    verify=mode=='verify'
    cfg,lm,lex,packet,rows,transfer,records,guard=inputs(out,data,cache)
    frozen=load(out/'setup.json')
    assert all(z['value']==0 for z in frozen.pop('observations'))
    assert frozen.pop('eligibility') and min(frozen.pop('located_gain'))>=.10 and frozen==cfg
    h,y,a,kind=probe.panel(packet,rows,False)
    history,targets,labels,cues=transfer
    timing={}
    # Rank both panels before any new outcome is read.
    raw=clock(timing,'query',forecast,lm,h[:,192:])
    signals,choices=clock(timing,'rank',probe.rank,h,raw,lex,probe.priority(len(h)),True)
    legacy=clock(timing,'transfer-query',forecast,lm,history[:,192:])
    old,actions=clock(timing,'transfer-rank',probe.rank,history,legacy,lex,probe.priority(2048,384),False)
    eq(legacy[2048::2],legacy[2049::2])
    actions['Guard']=guard
    estimates={}
    def save(name,arrays):
        estimates[name]=base.store(out,name,arrays,verify)
    save('forecast',dict(interior=raw,transfer=legacy))
    save('signals',signals)
    save('choices',choices)
    save('transfer-signals',old)
    save('transfer-choices',actions)
    costs,logits=scored(lm,h,y,raw,choices,timing)
    assert all(np.isfinite(v).all() for v in costs.values())
    save('reader',logits)
    save('costs',costs)
    core=probe.primary(signals,choices,costs,a,kind)
    moved=probe.transfer(old,actions,records,targets,cues,history,labels)
    assert cfg['frozen']==previous.old.frozen((lm,))[0]
    result=dict(raw=estimates,setup=digest(out/'setup.json'),decision=core['decision'],
                primary=core,transfer=moved)
    print('Primary',core['decision'],core['arms']['all'])
    print('Transfer Mass',moved['arms']['Mass'],'coverage',moved['coverage'])
    print('Synchronized seconds',timing)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        assert all(np.isfinite(v) and v>0 for v in timing.values())
        write(out/'timings.json',timing)
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
