"""F358. Test Paired word hierarchy and single contexts on verbs and adjectives."""
from pathlib import Path
import sys

import numpy as np
import torch

import action_panel as panel
import action_probe as probe
import subword_placement as old
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store

SPEC=panel.SPEC
MODULES=sorted(set(old.MODULES+list(panel.MODULES)+[
    'subword_actions','test_subword_actions','audit358','action_probe','audit325']))
ARMS=('Copy','Unpaired','Paired')
PIN='a25845d33365d111e848be8ea4cdac9679c012f0da39d1eeac85748d0e375b9f'


def inputs(out,root):
    # The F326 reference reached through F350 requires exactly three torch workers.
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.10)
    prior,p,known,data,_=old.inputs(root)
    f=p[353]=root/'exp_00353/001_placement'
    assert digest(f/'verified.json')==PIN
    target=load(f/'verified.json')
    assert digest(f/'setup.json')==target['setup']
    before=load(f/'setup.json')
    assert before.pop('observations') and before==prior
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f353=PIN,source=digest(out/'source.json'))
    meta=load(out/'source.json')
    assert meta['spec_sha256']==cfg['spec_sha256']
    assert all(cfg['code'][m]==sha for m,sha in meta['code'].items())
    for file,name in (('panel.npz','panel'),('rows.json','rows')):
        assert digest(out/file)==meta[name]
    for k in ('F257','F314','F327'):
        counts=np.asarray(meta['training'][k]['exposure'])
        assert counts.shape==(2,64) and counts.min()>0
    return cfg,p,known,data,dict(np.load(out/'panel.npz'))


def reference(p,known,data):
    order,y=old.probe.design()
    for n,key,x in (
        (350,'Binary-Matched',known['Adjacent']['Binary-Matched']),
        (351,'Context',old.word.cases(p,'Adjacent',data[4],data[2],data[3])['Context'])):
        expected=load(p[n]/'verified.json')['views']['Adjacent'][key]
        assert probe.tree.view(x,order,y)[0]==expected
    f=p[353]
    s=load(f/'verified.json')
    views,read=old.run(p,'Paired',data)
    reference=s['views']['Paired']
    for view,field,z in [('Paired-'+v,'data',x) for v,x in views.items()]+[('Paired','read',read)]:
        path=f/(view+'.npz')
        assert digest(path)==s['raw'][view]
        np.testing.assert_array_equal(z,np.load(path)[field],strict=True)
    assert old.probe.reads(read,*data[:2])==reference['reads']
    primary='Key-Matched'
    assert probe.tree.view(views[primary],order,y)[0]==reference[primary]
    print('F350, F351 and Paired F353 reproduced',reference[primary]['purity'])


def qualify(out,root,a):
    _,_,_,pieces,terms,markers,neutral,prior=panel.sources(root)
    for key,x in dict(terms=terms,markers=markers,neutral=neutral).items():
        np.testing.assert_array_equal(a[key],x)
    rows=load(out/'rows.json')
    assert len(set(x['doc'] for x in rows))==len(rows)==3072
    for i,row in enumerate(rows):
        k,offset=divmod(i,1536)
        u,j=divmod(offset,64)
        seq=a['ids'][k,u,j]
        assert row['shard'] in panel.SOURCES and row['pos']==panel.POS[u]
        assert row['word']==terms[k,j]
        assert b''.join(pieces[z] for z in seq)==row['text'].encode()
        assert panel.valid(k,row['word'],row['text'],row['pos'],pieces,seq)
        mask=panel.masked(seq,row['pos'])
        assert mask not in prior
        prior.add(mask)
    for k in range(2):
        x,neutral,edited=panel.render(a,k)
        assert edited.shape==(64,768,16)
        assert (np.unique(x,axis=0).shape[0]==len(x)==1536)
        assert len(set(map(bytes,edited.reshape(-1,16))))==49152
        assert np.all((edited!=x[panel.DONORS]).any(-1).sum(1)==768-12)


def preflight(out,root,cfg,p,known,data,a):
    probe.controls()
    qualify(out,root,a)
    reference(p,known,data)
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
        words=128,natural=3072,novel=98304,edits=98304,prior=3,mechanism=3,
        rounds=48,verdict=7).items()})
    write(out/'setup.json',cfg)


@torch.no_grad()
def encode(p,k,ids,markers):
    m=old.reopen(p,k)
    before=old.base.state(m)
    raw,key,wire=old.send(m,ids)
    decoded=old.base.reader.receive(m.tree,wire[:-1536],16,1)[1]
    table=m.tree.base.table.weight.detach().cpu().numpy()[markers]
    assert old.base.state(m)==before
    return dict(read=decoded,table=table,key=key,raw=raw)


def run(out,p,a,verify):
    order,y=old.probe.design()
    match=probe.pairs(y)
    results,raw={},{}
    def save(name,arrays):
        raw[name]=store(out,name,arrays,verify)[0]
    for i,title in enumerate(panel.NAMES):
        x,neutral,edited=panel.render(a,i)
        z=np.vstack((x,edited.reshape(-1,16),neutral))
        positions=np.repeat(panel.POS,64)
        save(title+'-inputs',dict(ids=z,pos=positions))
        views={}
        for k in ('Lexical',*ARMS):
            stem=title+'-'+k
            row=views[k]=dict(single={})
            if k=='Lexical':
                averaged,votes=probe.lexical(a['terms'][i],x,neutral)
            else:
                data=encode(p,k,z,a['markers'][i])
                save(stem,data)
                row['reads']=old.probe.reads(data['read'],z[:-1536],positions)
                averaged,votes=probe.learned(data)
                del data
            for label,value in averaged.items():
                row[label],fields=probe.tree.view(value,order,y)
                save(stem+'-'+label,fields)
            for label,value in votes.items():
                row['single'][label],fields=probe.singles(value,match)
                save(stem+'-Single-'+label,fields)
            print(title,k,row.get('reads'),[round(row[j]['purity'],4) for j in averaged],flush=True)
        key=old.probe.decide(views,'Key')
        msg=old.probe.decide(views,'Message')
        results[title]=dict(views=views,key=key,message=msg)
        print(title,key,msg,flush=True)
    verdict={k:probe.joint([r[k]['decision'] for r in results.values()]) for k in ('key','message')}
    return dict(setup=digest(out/'setup.json'),panels=results,raw=raw,
                results=verdict,decision=verdict['key'])


def main(mode,out,root):
    cfg,p,known,data,a=inputs(out,root)
    if mode=='preflight':
        return preflight(out,root,cfg,p,known,data,a)
    previous=load(out/'setup.json')
    assert previous.pop('observations') and cfg==previous
    verify=mode=='verify'
    s=run(out,p,a,verify)
    if verify:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['results'],'peak cuda reserved bytes',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
