"""F342. Reopen one exact segment after a story interruption, keeping the selector row-local."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit342
import resume_panel as panel
import resume_probe as probe
import subword_recall as core
import subword_suffix as old
from subword_common import bind,digest,load,observations,write

MODULES=sorted(set(core.MODULES)|set(panel.code())|{
    'resume_probe','subword_resume','test_subword_resume','audit333','audit342'})
eq=np.testing.assert_array_equal


def inputs(out,data,cache):
    panel.inputs(data,cache)
    source=load(out/'source.json')
    assert source['code']==panel.code() and source['spec']==digest(panel.SPEC)
    assert source['rows']==digest(out/'rows.json') and source['panel']==digest(out/'panel.npz')
    paths=panel.recent.paths(data)
    prior,_,_,_,lm,models,pieces=old.inputs(paths[325],data,cache)
    cfg=bind(paths[257],panel.SPEC,MODULES)
    assert '4090' in cfg['device'] and torch.get_float32_matmul_precision()=='highest'
    cfg.update(source=digest(out/'source.json'),f325=panel.recent.prev.F325,
               f329=panel.recent.F329,frozen=prior['frozen'],parameters=prior['parameters'])
    lex=panel.recent.prev.Words(*panel.recent.prev.tables(paths[257]))
    assert pieces==lex.surface and cfg['frozen']==load(paths[325]/'setup.json')['frozen']
    return cfg,paths,lm,models,lex,core.unpack(out/'panel.npz')


def arguments(packet,pilot,paths,models,timing):
    """Evaluator supplies expanded records, anonymous queries and independent ties."""
    bank,trial,resumed=panel.split(packet,pilot)
    records=bank[trial//4].copy()
    query=resumed[:,64:160].copy()
    swap,groups=probe.exchange(trial//4)
    tie=probe.tie_breaks(len(query))
    refp,refq=old.centers(paths)
    # Index each distinct stored record once. The selectors receive the same expanded arrays.
    wire,p,bits=old.clock('index',timing,old.index,models,bank.reshape(-1,64),refp,1)
    expanded=[z.reshape(len(bank),4,-1)[trial//4].copy() for z in (p,bits)]
    args=(records,query,query[swap].copy(),tie,*expanded)
    return args,(trial%4,resumed,groups),wire,refq


def rank(lm,models,lex,reference,timing,records,suffix,exchanged,tie,p,sign):
    """No row numbers, labels, group IDs, original positions or continuations."""
    n=len(suffix)
    assert records.shape==(n,4,64) and suffix.shape==exchanged.shape==(n,96)
    time=lambda name,fn,*args:old.clock(name,timing,fn,*args)
    query,q,bits=time('key',old.index,models,suffix.reshape(-1,16),reference,6)
    cosine,match=time('key-scan',probe.learned,p,q,sign,bits)
    tri=time('trigram',probe.trigrams,records,suffix,lex.surface)
    swapped=time('exchange',probe.trigrams,records,exchanged,lex.surface)
    raw=time('forecast',core.forecast,lm,suffix)
    literal=time('literal',probe.literal_batch,records,suffix,raw,lex)
    observed=time('likelihood',old.price,lm,records.reshape(-1,64),np.repeat(suffix,4,axis=0))
    signals=dict(Trigram=tri,Swap=swapped,Float=cosine,Sign=match,literal=literal,
                 price=observed.reshape(n,4,96),tie=tie)
    selections=time('decisions',probe.decisions,signals)
    assert all(np.isfinite(x).all() for x in signals.values())
    return signals,selections,dict(query=query,forecast=raw)


def reference(paths,lm,models):
    n=old.references(paths,lm,models)
    # Verify a fixed mixed read from F325 and its exact compact keys.
    f=paths[325]
    rows=load(f/'rows.json')
    packet=core.unpack(f/'panel.npz')
    h,t,_,_=old.probe.fold(rows,packet,False)
    ids=core.unpack(f/'results-Guard.npz')['ids'][:n]
    scored=old.story(lm,ids,t[:n])
    with np.load(f/'results-Guard.npz') as z:
        for k,v in scored.items():
            eq(z[k][:n],v)
    pmean,qmean=old.centers(paths)
    with np.load(f/'keys.npz') as z:
        # Use complete 256-row projection batches.
        p=old.index(models,h[:256,:192].reshape(-1,64),pmean,1)
        q=old.index(models,h[:128,192:].reshape(-1,16),qmean,6)
        for key,generated in [('p',p[0]),('ps',p[2]),('q',q[0]),('qs',q[2])]:
            eq(z[key][:len(generated)],generated)
    return n


def read(lm,observed,targets):
    table=old.story(lm,observed,targets)
    assert all(np.isfinite(a).all() for a in table.values())
    return table


def readings(lm,args,choices,truth,timing):
    addr,resumed,_=truth
    records,suffix=args[:2]
    target=resumed[:,160:]
    eq(probe.fetch(records,suffix,addr),resumed[:,:160])
    answer={}
    for k in (*probe.FIXED,'Suffix','Trigram'):
        ids=suffix if k=='Suffix' else probe.fetch(records,suffix,choices[k])
        answer[k]=old.clock('read-'+k,timing,read,lm,ids,target)
    # Direct mixed read verifies cached selection under the true chosen contexts.
    selected=answer.pop('Trigram')
    row=np.arange(len(target))
    for field,x in selected.items():
        bank=np.stack([answer[k][field] for k in probe.FIXED],axis=1)
        eq(bank[row,choices['Trigram']],x)
    return answer


def admission(out,cfg,paths,lm,models,lex,packet,checked):
    matched=reference(paths,lm,models)
    args,truth,wire,reference_q=arguments(packet,True,paths,models,{})
    address,resumed,groups=truth
    assert len(address)==512
    eq(np.bincount(address),np.full(4,128))
    eq(probe.fetch(args[0],args[1],address),resumed[:,:160])
    located=read(lm,resumed[:,:160],resumed[:,160:])
    a=rank(lm,models,lex,reference_q,{},*args)
    answers=readings(lm,args,a[1],truth,{})
    for key in ('pred','cost'):
        recovered=np.stack([answers[k][key] for k in probe.FIXED],axis=1)
        eq(recovered[np.arange(len(address)),address],located[key])
    ordinary=float(answers['Recent']['cost'].mean())
    full=float(located['cost'].mean())
    short=float(answers['Suffix']['cost'].mean())
    cfg.update(pilot=dict(located=full,recent=ordinary,suffix=short,
                          gain=ordinary-full,over_suffix=short-full),qualification=checked)
    print('Pilot, 128 quartets',cfg['pilot'],flush=True)
    # A different global order and an adversarial batch with just 32 untouched rows.
    order=np.random.default_rng(3427).permutation(512)
    change=np.r_[np.arange(32),np.full(480,32)]
    for index,keep in ((order,512),(change,32)):
        reindexed=[x[index] for x in args]
        b=rank(lm,models,lex,reference_q,{},*reindexed)
        for original,result in zip(a,b,strict=True):
            for k,v in original.items():
                # The packed query is six consecutive 16-ID slices per trial.
                # Check every byte of all six together under the row permutation.
                n=len(index)
                eq(result[k].reshape(n,-1)[:keep],v.reshape(n,-1)[index[:keep]],err_msg=k)
    altered=np.concatenate((resumed[:32,:160],resumed[:32,160:-1]),axis=1)
    altered[:,160:]=(altered[:,160:]+1)%10000
    costs=old.scoring.predict(lm,None,None,old.old.gpu(altered),old.old.gpu(resumed[:32,160:]))['cost']
    eq(costs[:,0],located['cost'][:32,0])
    assert not np.array_equal(costs[:,1:],located['cost'][:32,1:])
    fail=int(ordinary-full<.02 or short<=full)
    counts=dict(archives=(0,9),pilots=(0,512),report=(0,8192),opportunity=(fail,128),
                prior=(0,matched),order=(0,512),independence=(0,32),causal=(0,32),
                mixed=(0,len(address)),positions=(0,4),thresholds=(0,probe.limits()))
    cfg['observations']=observations(panel.SPEC,counts)
    assert cfg['frozen']==old.old.frozen((lm,*models))
    write(out/'setup.json',cfg)


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    if mode=='preflight':
        checked=audit342.qualify(out,data,cache)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.30)
    cfg,paths,lm,models,lex,packet=inputs(out,data,cache)
    if mode=='preflight':
        return admission(out,cfg,paths,lm,models,lex,packet,checked)
    setup=load(out/'setup.json')
    assert all(x['value']==0 for x in setup.pop('observations'))
    assert setup.pop('pilot')['gain']>=.02 and setup.pop('qualification') and setup==cfg
    verify=mode=='verify'
    timing={}
    args,truth,wire,qref=arguments(packet,False,paths,models,timing)
    signals,choices,extra=rank(lm,models,lex,qref,timing,*args)
    raw={}
    def save(name,data):
        raw[name]=old.reader.store(out,name,data,verify)
    save('features',dict(record=wire,**extra))
    save('signals',signals)
    save('choices',choices)
    answers=readings(lm,args,choices,truth,timing)
    for name,record in answers.items():
        save('results-'+name,record)
    scored=probe.evaluate(answers,choices,truth[0],truth[2])
    assert cfg['frozen']==old.old.frozen((lm,*models))
    result=dict(setup=digest(out/'setup.json'),raw=raw,**scored)
    print('Decision',scored['decision'],scored['effects'])
    for k,v in scored['arms'].items():
        print(k,v)
    print('Times',timing)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        assert all(np.isfinite(z) and z>0 for z in timing.values())
        write(out/'timings.json',timing)
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
