"""F364. Re-encode recovered text and train a readout to predict the original key."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store
import subword_shortcut as prev
import subword_carriage as base
import shortcut_probe as search
import reencode_probe as test

SPEC=HERE.parent/'tasks/00352-subword-reencode.json'
MODULES=prev.MODULES+['subword_reencode','reencode_probe','test_subword_reencode','audit364']
OLD=('Direct','Original','Reopen','Shortcut','Shuffled')
ROLES={'Source':'Shortcut','Wrong':'Shuffled'}


def inputs(root):
    c,p,m,*data=prev.inputs(root)
    q=p[361]=root/'exp_00361/001_shortcut'
    prior=load(q/'setup.json')
    assert prior.pop('observations') and prior==c
    s=load(q/'verified.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    for k,h in s['raw'].items():assert digest(q/(k+'.npz'))==h
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f361=digest(q/'verified.json'),frozen=c['frozen'],schedule=c['schedule'],
               panel=c['panel'],terms=c['terms'])
    return cfg,q,m,*data


def training_target(m,x):
    w,child=base.reader.send(m.tree,x,16)
    original=base.project(m,child).reshape(-1,4,128).mean(1,dtype='f8')
    # F361 calls the target field Reopen. It holds the original mean for F364.
    return dict(raw=prev.base.values(w).astype('<f2'),Direct=base.project(m,w),Reopen=original)


def collect(m,x,heads,full):
    before=time.monotonic()
    w,original=base.reader.send(m.tree,x,16)
    cost={'write':time.monotonic()-before}
    start=time.monotonic()
    recovered,read=base.openwire(m,w,64)
    cost['decode']=time.monotonic()-start
    start=time.monotonic()
    _,again=base.reader.send(m.tree,read,16)
    cost['rewrite']=time.monotonic()-start
    raw=dict(Original=original,Reopen=recovered,Reencode=again)
    keys={k:base.project(m,v) for k,v in raw.items()}
    vals={k:v.reshape(-1,4,128).mean(1,dtype='f8') for k,v in keys.items()}
    vals['Direct']=base.project(m,w)
    for name,head in heads.items():
        vals[name]=prev.projection(head,dict(raw=prev.base.values(w).astype('<f2')))
    ok=(read==x).all(1)
    assert ok.sum()>=1024
    np.testing.assert_array_equal(vals['Original'][ok],vals['Reencode'][ok])
    if not full:return vals,read,cost
    messages={k:prev.base.values(v).astype('<f2') for k,v in raw.items()}
    metrics={}
    for k,v in [('Message',messages),('Key',keys)]:
        v['Donor']=np.roll(v['Original'],-4,axis=0)
        metrics[k]=test.similarity(v,read,x)
    q=base.prev.send(m,x.reshape(-1,16))[1]
    evidence={k+j:v for k,d in [('Message',messages),('Key',keys)] for j,v in d.items()}
    return vals,read,cost,q,evidence,metrics


def prior(q,m,val):
    # Use the prior target only for the two prior checkpoints.
    return {k:prev.fit(q,k,m,None,val,None,True)[0] for k in search.ARMS}


def qualify(cfg,q,m,train,val,index,panel,edits):
    test.controls()
    search.controls()
    valid=prev.collect(m,val)
    known=prior(q,m,valid)
    ref=load(q/'verified.json')
    queries=base.prev.send(m,panel.reshape(-1,16))[1]
    small=prev.collect(m,panel)
    full=prev.collect(m,edits[0])
    for k,h in known.items():
        small[k]=prev.projection(h,small)
        full[k]=prev.projection(h,full)
    with np.load(q/'query.npz') as earlier:np.testing.assert_array_equal(queries,earlier['query'])
    for k in OLD:
        with np.load(q/(k+'.npz')) as a:np.testing.assert_array_equal(small[k],a['keys'])
        assert search.summarize(*search.search(queries,small[k]))[0]==ref['hits'][k]
        order,y=base.task.prev.design()
        assert base.task.prev.tree.view(base.task.groups(full[k]),order,y)[0]==ref['group'][k]
    # Test the intact path on a separate validation bank.
    _,read=base.openwire(m,valid['wire'],64)
    intact=(read==val).all(1)
    again=training_target(m,read)
    assert intact.sum()>512 and not intact.all()
    np.testing.assert_array_equal(again['Reopen'][intact],valid['Original'][intact])
    batch=prev.pair(training_target(m,train[index[0]]))
    for k in search.ARMS:
        h,step=prev.new(m,batch,k)
        value=search.loss(h,batch,k)[0].detach()
        loss,norm=step(batch,prev.base.gpu(.001))
        assert abs(float(loss-value))<.002 and norm>0
        assert all(v.grad is not None for v in h.parameters())
        assert all(v.grad is None for v in m.parameters())
    assert prev.base.state(m)==cfg['frozen']
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
            records=8192,controls=5,writer=1024,pooling=49152,cases=7,updates=2).items()})


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,q,m,*data=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,q,m,*data)
        return write(setup,cfg)
    saved=load(setup)
    assert saved.pop('observations') and saved==cfg
    train,val,index,panel,(edits,_)=data
    verify=mode=='verify'
    valid=prev.collect(m,val)
    heads=prior(q,m,valid)
    center=valid['Original'].mean(0)
    valid['Reopen']=valid['Original']
    records=None if verify else prev.pair(training_target(m,train))
    raw,training={},{}
    for name,k in ROLES.items():
        heads[name],training[k]=prev.fit(out,k,m,records,valid,index,verify)
        assert prev.base.state(m)==cfg['frozen']
    def record(k,t):raw[k]=store(out,k,t,verify)[0]
    keys,read,clock,query,proof,stats=collect(m,panel,heads,True)
    words,written,more=collect(m,edits,heads,False)
    assert prev.base.state(m)==cfg['frozen']
    record('trace',dict(**proof,query=query,ids=panel,read=read,center=center))
    record('edits',dict(ids=edits,read=written))
    correct=(panel==read).all(1)
    hits,top,group={},{},{}
    order,y=base.task.prev.design()
    for k,x in keys.items():
        ids,ties=search.search(query,x)
        h,top[k]=search.summarize(ids,ties)
        centered,dead=search.search(query-center,x-center)
        hits[k]=dict(**h,subsets=test.subsets(top[k],correct),
                     centered=search.summarize(centered,dead)[0])
        record(k,dict(keys=x,ids=ids,ties=ties,centered=centered,dead=dead))
        group[k],e=base.task.prev.tree.view(base.task.groups(words[k]),order,y)
        record(k+'-tree',e)
        if k in OLD:
            known=load(q/'verified.json')
            assert h==known['hits'][k] and group[k]==known['group'][k]
        print(k,h['first'],hits[k]['centered']['first'],group[k]['hit'],flush=True)
    result=test.judge(top,correct,True)
    if training['Shortcut']['steps']<4096:
        result['secondary']['decision']='negative'
        result['stopped']=True
    if not verify:write(out/'timings.json',dict(panel=clock,edits=more))
    s=dict(setup=digest(setup),training=training,roles=ROLES,raw=raw,hits=hits,group=group,
           similarity=stats,report=test.details(panel,read),edits=test.details(edits,written),**result)
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'],s['secondary']['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
