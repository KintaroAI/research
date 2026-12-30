"""F363. Frozen, unlabeled passage encodings for two readings of a single spelling."""
from pathlib import Path
import sys
import numpy as np
import torch

import sense_panel as panel
import sense_probe as probe
import sense_examples as page
import subword_actions as previous
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store

old=previous.old
SPEC=panel.SPEC
MODULES=sorted(set(previous.MODULES+list(panel.MODULES)+[
    'sense_labels','sense_examples','sense_probe','subword_homographs',
    'test_subword_homographs','audit363']))


def inputs(out,root):
    f=root/'exp_00358/001_actions'
    c,p,_,_,_=previous.inputs(f,root)
    earlier=load(f/'setup.json')
    assert earlier.pop('observations') and c==earlier
    assert digest(f/'verified.json')==panel.PIN
    info=load(out/'source.json')
    assert info['pool']==digest(out/'pool.json')
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f358=panel.PIN,source=digest(out/'source.json'),panel=digest(out/'panel.json'))
    assert cfg['spec_sha256']==info['spec_sha256'] and info['f358']==cfg['f358']
    assert all(cfg['code'][k]==h for k,h in info['code'].items())
    a=load(out/'panel.json')
    assert cfg['code']['sense_labels']==a['annotations']
    x=np.asarray([r['ids'] for r in a['rows']],dtype='<u2')
    assert x.shape==(256,16)
    b=x.copy()
    b[:,7]=info['marker'][panel.NEUTRAL]
    assert np.all((x!=b).sum(1)==1)
    return cfg,p,f,a['rows'],np.vstack((x,b))


def inspect_cases(out,root,rows,ids):
    _,_,tok,pieces,docs,marker,older=panel.inputs(root)
    assert len(set(r['doc'] for r in rows)-set(docs))==256
    assert len(set(map(bytes,ids)))==512 and set(map(bytes,ids)).isdisjoint(older)
    training=load(out/'source.json')['training']
    assert len({r['word'] for r in rows})==16
    for j,r in enumerate(rows):
        k=r['word']
        assert r['cue']==j%2 and rows[j//16*16]['word']==k
        assert (k in panel.CUES)==(j<128)
        assert all(q['exposure'][k]>0 for q in training.values())
        assert ids[j,7]==marker[k] and ids[j+256,7]==marker[panel.NEUTRAL]
        assert tok.encode(r['text']).ids==r['ids']
        raw=b''.join(pieces[h] for h in ids[j+256]).decode()
        assert tok.encode(raw).ids==ids[j+256].tolist()
    for i in range(0,len(rows),4):
        a,b,c,d=map(panel.roots,rows[i:i+4])
        assert not (a|b)&(c|d)


@torch.no_grad()
def send(m,x):
    # The 3090 rounds a few keys differently with a smaller GEMM. Keep the
    # original F358 projection shape. Only requested rows are encoded or used.
    wire,_=old.base.reader.send(m.tree,x,16)
    raw=old.base.values(wire)
    padded=np.zeros((52224,512),dtype=raw.dtype)
    padded[:len(raw)]=raw
    key=m.key(old.base.gpu(padded))[:len(raw)].half().cpu().numpy()
    return raw.astype('<f2'),key,wire


def reference(p,f):
    s=load(f/'verified.json')
    for name,body in s['panels'].items():
        v=body['views']
        assert old.probe.decide(v,'Key')==body['key']
        assert old.probe.decide(v,'Message')==body['message']
        x=np.load(f/(name+'-inputs.npz'))['ids'][:1536]
        for arm in probe.ARMS:
            m=old.reopen(p,arm)
            raw,key,wire=send(m,x)
            read=old.base.reader.receive(m.tree,wire,16,1)[1]
            stem=name+'-'+arm
            path=f/(stem+'.npz')
            assert digest(path)==s['raw'][stem]
            with np.load(path) as z:
                for field,val in (('raw',raw),('key',key),('read',read)):
                    np.testing.assert_array_equal(val,z[field][:1536],strict=True)
            print('F358 reproduced',name,arm,len(read),flush=True)


def encode(p,arm,x,order):
    m=old.reopen(p,arm)
    before=old.base.state(m)
    raw,key,wire=send(m,x[order])
    read=old.base.reader.receive(m.tree,wire,16,1)[1]
    assert old.base.state(m)==before
    idx=np.argsort(order)
    result=dict(Message=raw[idx],Key=key[idx],read=read[idx])
    for kind in probe.KINDS:
        assert np.isfinite(result[kind]).all()
    ok=read[idx]==x
    exact=ok.all(1).reshape(2,2,128).mean(-1)
    assert exact.min()>=.95
    return result,exact.tolist()


def preflight(out,root,cfg,p,f,rows,x,order):
    probe.controls()
    inspect_cases(out,root,rows,x)
    reference(p,f)
    # No new similarities scored until intact passage replay qualifies all models.
    cfg['checks']={}
    for arm in probe.ARMS:
        data,rates=encode(p,arm,x,order)
        second,_=encode(p,arm,x,np.arange(len(x)))
        for field,value in data.items():
            np.testing.assert_array_equal(value,second[field],strict=True)
        cfg['checks'][arm]=dict(stamp={k:panel.prior.stamp(z) for k,z in data.items()},rates=rates)
        print('Recovery',arm,rates)
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
        words=16,passages=256,novel=512,sets=64,prior=6,mechanism=3,recovery=1536,decision=8).items()})
    write(out/'setup.json',cfg)


def run(out,p,checks,rows,x,order,replay):
    raw={}
    def save(label,fields):
        raw[label]=store(out,label,fields,replay)[0]
    save('inputs',dict(ids=x,order=order))
    views=probe.shortcuts(*np.split(x,2))
    for arm in probe.ARMS:
        data,rates=encode(p,arm,x,order)
        assert rates==checks[arm]['rates']
        assert {k:panel.prior.stamp(z) for k,z in data.items()}==checks[arm]['stamp']
        save(arm,data)
        for kind in probe.KINDS:
            for view,value in probe.representations(data[kind]).items():
                views[arm+'-'+kind+'-'+view]=value
    panels={}
    for i,title in enumerate(panel.NAMES):
        metrics={}
        for key,value in views.items():
            z=value[i*128:(i+1)*128]
            score,arr=probe.summary(probe.distances(z))
            save(title+'-'+key,arr)
            metrics[key]=score
        assert metrics['Marker']['rate']==.5
        results={kind+'-'+view:probe.decide(metrics,kind,view)
                 for kind in probe.KINDS for view in ('Natural','Change')}
        terms=[r['word'] for r in rows[i*128:(i+1)*128:16]]
        panels[title]=dict(views=metrics,terms=terms,results=results)
        print(title,results,flush=True)
    page.make_page(out,rows,panels,replay)
    return dict(setup=digest(out/'setup.json'),panels=panels,raw=raw,page=digest(out/'examples.html'),
                decision=panels['Sense']['results']['Key-Natural']['decision'])


def main(mode,out,root):
    cfg,p,f,rows,x=inputs(out,root)
    order=np.random.default_rng(3634).permutation(len(x))
    if mode=='preflight':
        return preflight(out,root,cfg,p,f,rows,x,order)
    earlier=load(out/'setup.json')
    checks=earlier.pop('checks')
    assert earlier.pop('observations') and earlier==cfg
    replay=mode=='verify'
    s=run(out,p,checks,rows,x,order,replay)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['decision'],'peak cuda reserved bytes',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
