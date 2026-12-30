"""F408. Select, score and mix retrieved text read from a byte-limited memory."""
from pathlib import Path
import sys
import torch
import numpy as np
from subword_common import HERE,bind,digest,load,observations,stream,write
from subword_countwords import store
import subword_confirm as confirm
import subword_donor as previous
import subword_twinroots as twin
import subword_usefulbits as literal
import payload_probe as task

SPEC=HERE.parent/'tasks/00396-subword-payload.json'
MODULES=sorted(set(literal.MODULES+previous.MODULES+twin.MODULES+confirm.CODE)|
               {'subword_payload','audit408','test_subword_payload','payload_probe'})
eq=np.testing.assert_array_equal


def memory(tree,records,freq):
    a={}
    for k,x in [('Tail',records[:,10:]),('Exact',records)]:
        w=a[k+'Wire']=literal.pack(x)
        a[k]=literal.unpack(w,x.shape[1]).astype('<u2')
        eq(x,a[k])
    _,wire,_=twin.short.encode(tree,records,'Hybrid')
    a['RootWire']=wire
    a['Root']=twin.short.choices(tree,wire,'Hybrid').reshape(-1,64)
    assert wire.shape==(len(records),96)
    data=literal.huffman(records,freq)
    a['stream']=np.frombuffer(data,dtype='u1')
    pos=10000
    start=[]
    for _ in records:
        start.append(pos)
        pos+=2+int.from_bytes(data[pos:pos+2],'little')
    assert pos==len(data)
    a['offset']=np.array(start,dtype='<u4')
    return a


def inputs(root):
    f=root/'exp_00257/001_corpus'
    cfg=bind(f,SPEC,MODULES)
    c,p,_,lm,prior,_,q,y,order=previous.inputs(root)
    s=root/'exp_00392/001_donor'
    report=load(s/'verified.json')
    assert report==load(s/'scores.json') and report['setup']==digest(s/'setup.json')
    assert load(s/'setup.json')['f386']==c['f386']
    assert digest(s/'reads.npz')==report['raw']['reads']
    a={k:prior[k] for k in task.GROUPS}
    with np.load(s/'reads.npz') as z:
        a.update(order=order,suffix=z['suffix'])
        original=z['Tree']
        eq(prior['accepted'],z['accepted'])
        eq(prior['TreeIndex'],z['TreeIndex'])
    with np.load(p/'panel.npz') as z:
        records=np.vstack((z['active'][256:,:64],z['fill'][256:]))
    with np.load(p/'bank.npz') as z:banks=z['bank']
    with np.load(p/'trace.npz') as z:
        top=z['tree'][:,:,:2]
        assert z['keys'].dtype==np.float16 and z['keys'].shape==(len(records),128)
        a['reference']=z['reference']
    a['candidates']=np.concatenate([bank[ids] for bank,ids in zip(banks,top,strict=True)])
    eq(np.unique(banks),np.arange(len(records)))
    exact=confirm.unpack(p/'choice-Two.npz')
    eq(a['candidates'][np.arange(len(order)),exact['rank']],prior['TreeIndex'])
    v=root/'exp_00367/001_shortbits'
    r=load(v/'verified.json')
    assert r==load(v/'scores.json') and digest(v/'setup.json')==r['setup']
    assert load(v/'setup.json')['f257']==cfg['f257']
    assert digest(v/'Hybrid.pt')==r['training']['Hybrid']['weights']
    assert digest(v/'Hybrid-Hybrid.npz')==r['raw']['Hybrid-Hybrid.npz']
    tree=twin.writer(v)
    cfg.update(f258=c['f258'],f367=digest(v/'verified.json'),f386=c['f386'],
               f392=digest(s/'verified.json'),reader=c['reader'],writer=twin.frozen_hash(tree))
    freq=load(f/'verified.json')['splits']['train']['frequencies']
    rules=load(p/'setup.json')['rules']
    return cfg,f,v,lm,tree,freq,records,banks,a,exact,original,rules,q,y


def predict(lm,x,q,y):
    return previous.ref.story(lm,np.column_stack((x,q)),y)['cost']


def decide(lm,x,q,ids,ref,rules):
    past=x[ids].reshape(2*len(ids),-1)
    recent=np.repeat(q,2,axis=0)
    joint=np.column_stack((past,recent))
    c=[]
    for i in [0,32,64]:
        c.append(previous.ref.story(lm,joint[:,:past.shape[1]+i],recent[:,i:i+32])['cost'])
    cost=np.column_stack(c).reshape(-1,2,96)
    rank,features=confirm.probe.prior.signals(cost,ref)
    active=confirm.probe.select('Two',features,rules)
    return dict(rank=rank,features=features,accepted=active['accepted'],observed=cost)


def check(f,v,lm,tree,freq,a,q):
    old=stream(f,'report')[np.arange(512)[:,None]*3072+np.arange(256)]
    values=memory(tree,old.reshape(-1,64),freq)
    with np.load(v/'Hybrid-Hybrid.npz') as z:
        eq(values['RootWire'],z['wire'])
        eq(values['Root'],z['pred'])
    task.controls()
    from hedge_probe import controls
    controls()
    eq(a['reference'][:32],confirm.prior.prior.reference_cost(lm,q[:32]))
    return dict(sources=4,queries=7680,roots=2048,references=32,literals=2,future=32,thresholds=8)


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,f,v,lm,tree,freq,records,banks,a,exact,original,rules,q,y=inputs(root)
    setup=out/'setup.json'
    def verify_frozen():
        assert twin.frozen_hash(tree)==cfg['writer'] and previous.ref.old.frozen((lm,))[0]==cfg['reader']
    if mode=='preflight':
        counts=check(f,v,lm,tree,freq,a,q)
        ids=a['candidates'][:32]
        tags=decide(lm,records,q[:32],ids,a['reference'][:32],rules)
        for k,z in tags.items():eq(z,exact[k][:32])
        rows=records[ids[np.arange(32),tags['rank']]]
        eq(original[:32],predict(lm,rows,q[:32],y[:32]))
        later=y[:32].copy()
        later[:,16:]=(later[:,16:]+1)%10000
        eq(original[:32,:16],predict(lm,rows,q[:32],later)[:,:16])
        verify_frozen()
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(setup,cfg)
    saved=load(setup)
    assert saved.pop('observations') and saved==cfg
    payload=memory(tree,records,freq)
    del records
    sizes=task.storage(payload,banks)
    verify=mode=='verify'
    raw={'payload':store(out,'payload',payload,verify)[0]}
    print('Wrote payloads',sizes,flush=True)
    ids=a['candidates']
    for arm in task.ARMS:
        x=payload[arm]
        choices=decide(lm,x,q,ids,a['reference'],rules)
        if arm=='Exact':
            for k,z in choices.items():eq(z,exact[k])
        a[arm+'Rank']=choices['rank']
        a[arm+'Accept']=choices['accepted']
        a[arm+'Observed']=choices['observed']
        for k in ([arm] if arm=='Exact' else [arm,arm+'Fixed']):
            rank=a[arm+'Rank'] if k==arm else a['ExactRank']
            selected=ids[np.arange(len(q)),rank]
            a[k]=predict(lm,x[selected],q,y)
        if arm=='Exact':eq(original,a[arm])
        print(arm,'scored',flush=True)
    verify_frozen()
    raw['reads']=store(out,'reads',a,verify)[0]
    result=task.compare(a)
    result.update(storage=sizes,setup=digest(setup),raw=raw)
    if verify:assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(result['tests'],flush=True)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
