"""F368. Check whether actors retain the same use when names swap between clues."""
from pathlib import Path
import sys

import torch
import numpy as np

import attachment_panel as panel
import attachment_probe as probe
import attachment_examples as page
import subword_homographs as prior
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store

SPEC=panel.SPEC
PIN='45747a44d1aa00a5fdc46bfcb8429cd7a134f915b37200241a7de914635f2eda'
MODULES=sorted(set(prior.MODULES+[
    'subword_attachments','test_subword_attachments','attachment_panel','attachment_probe',
    'attachment_examples','audit368']))
eq=np.testing.assert_array_equal


def inputs(root):
    f=root/'exp_00363/001_homographs'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['setup']==digest(f/'setup.json')
    earlier,p,_,_,x=prior.inputs(f,root)
    cfg=load(f/'setup.json')
    assert cfg.pop('observations') and cfg.pop('checks') and earlier==cfg
    setup=bind(p[257],SPEC,MODULES)
    a,text,paths=panel.source(root)
    a['order']=np.random.default_rng(3681).permutation(512)
    setup.update(f363=PIN,inputs={k:fingerprint(v) for k,v in a.items()})
    return setup,p,f,x,a,text,paths


def reference(p,f,x):
    s=load(f/'verified.json')
    assert digest(f/'inputs.npz')==s['raw']['inputs']
    with np.load(f/'inputs.npz') as z:
        order=z['order']
        eq(x,z['ids'],strict=True)
    for arm in probe.ARMS:
        path=f/(arm+'.npz')
        assert digest(path)==s['raw'][arm]
        z,_=prior.encode(p,arm,x,order)
        with np.load(path) as records:
            for k,v in z.items():
                eq(records[k],v,strict=True)
        for kind in prior.probe.KINDS:
            for view,data in prior.probe.representations(z[kind]).items():
                name=arm+'-'+kind+'-'+view
                for title,q in zip(('Sense','Role'),np.split(data,2)):
                    metrics=prior.probe.summary(prior.probe.distances(q))[0]
                    assert metrics==s['panels'][title]['views'][name]
        print('F363 reproduced',arm,'both panels',flush=True)


def stamp(fields):
    return {k:fingerprint(v) for k,v in fields.items()}


@torch.no_grad()
def encode(p,arm,a,order):
    ids=np.vstack([a['ids'],a['hidden']])
    z,rates=prior.encode(p,arm,ids,order)
    x=z['read'][:256]
    eq(x,a['ids'],strict=True)
    eq(panel.oracle(x,a['actors'],a['tails']),np.indices(panel.SHAPE)[-1])
    if arm=='Paired':
        # Use only recovered text and fixed alphabetical subject order.
        m=prior.old.reopen(p,arm)
        before=prior.old.base.state(m)
        sorted_ids=panel.actor_order(x,a['actors'])
        local=np.tile(sorted_ids.reshape(-1,8),(1,2))
        to_key=np.vstack((x,sorted_ids,local))
        ix=np.random.default_rng(3682).permutation(len(to_key))
        raw,key,_=prior.send(m,to_key[ix])
        raw,key=raw[np.argsort(ix)],key[np.argsort(ix)]
        eq(z['Message'][:256],raw[:256],strict=True)
        eq(z['Key'][:256],key[:256],strict=True)
        assert prior.old.base.state(m)==before
        table=m.tree.base.table.weight.detach().cpu().numpy()[:10000]
        z.update(ids=to_key,raw=raw,keys=key,table=table,ix=ix)
    assert all(np.isfinite(x).all() for x in z.values())
    return z,dict(originals=int((ids[:256]==x).all(1).sum()),
                  masked=int((ids[256:]==z['read'][256:]).all(1).sum()))


def preflight(out,cfg,p,f,x,a,paths):
    probe.controls()
    cfg['training']=panel.qualify(a,paths)
    reference(p,f,x)
    cfg['checks']={}
    for arm in probe.ARMS:
        z,reads=encode(p,arm,a,a['order'])
        other,_=encode(p,arm,a,np.arange(512))
        assert stamp(z)==stamp(other)
        cfg['checks'][arm]=dict(stamp=stamp(z),reads=reads)
        print(arm,'recovery',reads,flush=True)
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
        readable=64,texts=256,choices=512,prior=6,exact=768,reencode=256,mechanism=4,decision=8).items()})
    write(out/'setup.json',cfg)


def run(out,p,a,text,checks,replay):
    raw,views,reads={},{},{}
    def save(name,z):
        raw[name]=store(out,name,z,replay)[0]
    def record(name,z):
        scores,data=probe.score(z)
        views[name]=scores
        save(name,data)
        print(name,round(scores['rate'],4),scores['orders'],scores['p'],flush=True)
    save('inputs',a)
    for arm in probe.ARMS:
        z,reads[arm]=encode(p,arm,a,a['order'])
        assert checks[arm]==dict(stamp=stamp(z),reads=reads[arm])
        save(arm,z)
        for kind in prior.probe.KINDS:
            full,mask=np.split(z[kind].astype('f8'),2)
            name=arm+'-'+kind
            record(name,full)
            record(name+'-Masked',mask)
            record(name+'-Change',full-mask)
            assert views[name+'-Masked']['ties']==512
        if arm=='Paired':
            record('Sorted',z['keys'][256:512])
            record('LocalKey',z['keys'][512:].reshape(256,256))
            for name,v in probe.local(a['ids'],z['ids'][256:512],z['table']).items():
                record(name,v)
    assert views['Counts']['ties']==512 and views['First']['orders']==[1.,0.]
    result=probe.verdict(views)
    page.create(out,text,views,replay)
    return dict(setup=digest(out/'setup.json'),views=views,reads=reads,raw=raw,
                result=result,decision=result['decision'],page=digest(out/'examples.html'))


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    cfg,p,f,x,a,text,paths=inputs(root)
    if mode=='preflight':
        return preflight(out,cfg,p,f,x,a,paths)
    earlier=load(out/'setup.json')
    checks=earlier.pop('checks')
    assert earlier.pop('observations') and earlier.pop('training') and earlier==cfg
    replay=mode=='verify'
    s=run(out,p,a,text,checks,replay)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['result'],'peak cuda reserved bytes',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
