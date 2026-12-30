"""F385. Two retrieval rules and a label-free support hierarchy on reused noun passages."""
from pathlib import Path
import sys

import numpy as np
import torch

import subword_alias as prior
import audit382
import fusion_probe as probe
from subword_common import HERE,bind,load,digest,write,observations
from subword_countwords import store

SPEC=HERE.parent/'tasks/00373-subword-fusion.json'
PIN='25c23fefd85bfff6ddd094aabde595d5ed4a8da33ce7e6bd57853d8e604842f8'
MODULES=sorted(set(prior.MODULES+[
    'subword_fusion','fusion_probe','fusion_tree','test_subword_fusion','audit385']))
placement=prior.prior.old
eq=np.testing.assert_array_equal


def nouns(p,verbs):
    f=p[353]
    s=load(f/'verified.json')
    names=load(f/'setup.json')['terms']
    assert set(names).isdisjoint(np.load(verbs/'panel.npz')['terms'].ravel())
    docs=set()
    for n in (330,313):
        with np.load(p[n]/'panel.npz') as a:
            docs.update(a['doc'].ravel())
    assert len(docs)==1536 and docs.isdisjoint(r['doc'] for r in load(verbs/'rows.json'))
    assert digest(f/'inputs.npz')==s['raw']['inputs']
    native,legacy,idx,ids=placement.word.panel(p)
    with np.load(f/'inputs.npz') as x:
        eq(native,x['ids'][:1536],strict=True)
        pos=x['pos'][:1536]
    strict=legacy.copy()
    extras=np.isin(strict,ids)
    assert extras.sum()==21
    strict[extras]=legacy[0,pos[0]]
    assert not np.isin(strict,ids).any() and len(set(map(bytes,strict)))==1536
    ordered=np.take_along_axis(idx,pos[idx].argsort(axis=1,kind='stable'),axis=1)
    eq(pos[ordered],np.tile(np.repeat([4,11],12),(64,1)))
    eq(native[ordered,pos[ordered]],np.repeat(ids[:,None],24,axis=1))
    return dict(original=native,legacy=legacy,strict=strict,pos=pos,idx=idx,markers=ids,order=ordered)


def inputs(root):
    f=root/'exp_00382/001_alias'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['setup']==digest(f/'setup.json')
    earlier,p,verbs,t,b,_=prior.inputs(root)
    before=load(f/'setup.json')
    assert before.pop('observations') and before.pop('checks') and earlier==before
    for k,values in (('schedule',t),('evidence',b)):
        path=f/(k+'.npz')
        assert digest(path)==s['raw'][k]
        with np.load(path) as z:
            for field,x in values.items():
                eq(z[field],x,strict=True)
    tables=dict(schedule=t,inputs=nouns(p,verbs),indices=dict(selected=b['selected'],
                                                             permutations=probe.branch.placements()))
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f353=digest(p[353]/'verified.json'),f382=PIN,
               sources={k:prior.stamp(z) for k,z in tables.items()})
    return cfg,f,p,tables


@torch.no_grad()
def packets(p,data):
    m=placement.reopen(p,'Paired')
    before=placement.base.state(m)
    x=np.vstack([data['legacy'],data['strict']])
    raw,key,wire=prior.reader.send(m,x)
    read=placement.base.reader.receive(m.tree,wire[1536:],16,1)[1]
    assert before==placement.base.state(m)
    # Preserve F353's original average order for the historical check only.
    mean=key[data['idx']].mean(1,dtype=float)
    v=placement.probe.tree.unit(mean)
    path=p[353]/'Paired-Key-Context.npz'
    s=load(p[353]/'verified.json')
    assert digest(path)==s['raw']['Paired-Key-Context']
    eq(np.load(path)['data'],v,strict=True)
    order,labels=placement.probe.design()
    assert placement.probe.tree.view(v,order,labels)[0]==s['views']['Paired']['Key-Context']
    print('F353 masked noun reference reproduced',flush=True)
    idx=data['order'].T
    return dict(raw=raw[1536:][idx],key=key[1536:][idx],read=read[idx],hidden=data['strict'][idx])


def rates(z):
    ok=(z['read']==z['hidden']).all(2).reshape(24,2,8,4)
    return (float(ok.mean()),1536),(float(ok.mean((0,1,3)).min()),192)


def preflight(out,root,cfg,f,p,tables):
    audit382.audit(f,root)
    probe.controls()
    prior.probe.controls(tables['schedule'])
    z=packets(p,tables['inputs'])
    masked,worst=rates(z)
    print('F385 readback',masked,worst)
    obs=dict(contexts=(0,1536),splits=(0,384),masked=masked,worst=worst,prior=(0,2),
             routing=(0,4),mechanism=(0,4),decision=(0,9))
    cfg.update(checks=prior.stamp(z),observations=observations(SPEC,obs))
    write(out/'setup.json',cfg)


def run(out,replay,cfg,f,p,tables):
    before=load(out/'setup.json')
    checks=before.pop('checks')
    assert before.pop('observations') and before==cfg
    z=packets(p,tables['inputs'])
    assert prior.stamp(z)==checks
    a,b=rates(z)
    assert a[0]>=.99 and b[0]>=.95
    raw,results={},{}
    def save(k,v):
        raw[k]=store(out,k,v,replay)[0]
    for name,fields in tables.items():
        save(name,fields)
    save('data',z)
    for n in (1,4,24):
        report,trace,boot=probe.measure(z,tables['schedule'],tables['indices']['permutations'],
                                        tables['indices']['selected'],n)
        results[str(n)]=report
        save('choices-'+str(n),trace)
        save('draws-'+str(n),boot)
        print(n,{k:round(v['rate'],5) for k,v in report['views'].items()},report['connection'],flush=True)
    return dict(setup=digest(out/'setup.json'),results=results,raw=raw,
                decision=results['4']['Fusion']['decision'])


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    args=inputs(root)
    if mode=='preflight':
        return preflight(out,root,*args)
    replay=mode=='verify'
    s=run(out,replay,*args)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['decision'],s['results']['4']['Fusion'],'peak reserved',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
