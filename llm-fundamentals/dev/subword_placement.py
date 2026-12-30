"""F353. Read the same word from the input table, saved tree and search projection."""
from pathlib import Path
import sys
import torch
import numpy as np

from subword_common import HERE,bind,digest,load,write,observations
import subword_fork as prior
import subword_origin as word
import subword_sibling as base
from subword_countwords import store
import placement_probe as probe

SPEC=HERE.parent/'tasks/00341-subword-placement.json'
MODULES=sorted(set(prior.MODULES+list(word.FILES)+[
    'subword_placement','test_subword_placement','placement_probe','audit353']))
PIN={340:'c5aa3b07dc04e1aa32acb833ab0456bfeef2644765afc37ab5aa68973399bcac',
     350:word.PIN,351:'15da5a6ff0fc0bb9d45d7a8f1e058d90f179d5b6cca4d2b5fef7bff310456ba6'}
ARMS=(*prior.CONTROLS,*prior.task.ARMS)


def inputs(root):
    p={**prior.ref.paths(root),**word.BASE.paths(root)}
    cfg=bind(p[257],SPEC,MODULES)
    assert '3090' in cfg['device']
    for n,name in ((332,'align'),(340,'fork'),(350,'grouping'),(351,'origin')):
        f=p[n]=root/f'exp_{n:05d}'/('001_'+name)
        cfg['f'+str(n)]=sha=digest(f/'verified.json')
        if n in PIN:assert sha==PIN[n]
        c=load(f/'setup.json')
        s=load(f/'verified.json')
        assert load(f/'scores.json')==s and digest(f/'setup.json')==s['setup']
        for module,h in c['code'].items():assert digest(HERE/(module+'.py'))==h
        if n in (340,350,351):
            for k,h in s['raw'].items():assert digest(f/(k+'.npz'))==h
    assert load(p[340]/'setup.json')['f332']==cfg['f332']
    c,known=word.prior.inputs(root)
    torch.use_deterministic_algorithms(False)
    prev=load(p[350]/'setup.json')
    assert prev.pop('observations') and c==prev
    cfg['terms']=c['terms']
    ids,neutral,idx,nouns=word.panel(p)
    a,b=(dict(np.load(p[j]/'panel.npz')) for j in (330,313))
    pos=np.r_[a['pos'].ravel(),b['pos'].ravel()].astype(int)
    edited=word.BASE.prior.edits(a,b['markers'])[2:]
    assert edited.shape==(64,768,16)
    assert (edited[:,np.arange(768),pos[:768]]==nouns[:,None]).all()
    target=np.vstack([ids,edited.reshape(-1,16)])
    return cfg,p,known,(target,pos,idx,nouns,neutral),b


def reopen(p,k):
    if k in prior.task.ARMS:
        m=prior.task.fresh(p[314])
        n=340
    else:
        m=prior.ref.earlier(p,'Start')
        n=327 if k in ('Copy','Sibling') else 332
    path=p[n]/(k+'.pt')
    s=load(p[n]/'verified.json')
    assert digest(p[n]/'setup.json')==s['setup']
    assert digest(path)==s['training'][k]['weights']
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.eval()


@torch.no_grad()
def send(m,x):
    wire,_=base.reader.send(m.tree,x,16)
    raw=base.values(wire)
    key=m.key(base.gpu(raw)).half().cpu().numpy()
    return raw.astype('<f2'),key,wire


def preflight(out,cfg,p,known,b,data):
    probe.controls()
    order,y=probe.design()
    for n,key,x in (
        (350,'Binary-Matched',known['Adjacent']['Binary-Matched']),
        (351,'Context',word.cases(p,'Adjacent',data[4],data[2],data[3])['Context'])):
        expected=load(p[n]/'verified.json')['views']['Adjacent'][key]
        assert probe.tree.view(x,order,y)[0]==expected
    ids=prior.ref.breadth.edit(b).reshape(-1,16)
    for k in ARMS:
        m=reopen(p,k)
        raw,proj,wire=send(m,ids)
        read=base.reader.receive(m.tree,wire[:768],16,1)[1]
        with np.load(p[340]/(k+'.npz')) as a:
            for z,key in ((raw,'raw'),(proj,'key'),(read,'open16')):
                np.testing.assert_array_equal(z,a[key],strict=True)
        print(k,'matched F340',len(wire))
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
                    cases=49152,models=7,originals=5376,earlier=2,decisions=7).items()})
    write(out/'setup.json',cfg)


def run(p,k,data):
    ids,pos,idx,nouns,neutral=data
    m=reopen(p,k)
    before=base.state(m)
    packets=send(m,np.vstack((ids,neutral)))
    decoded=base.reader.receive(m.tree,packets[2][:len(ids)],16,1)[1]
    # The table and projected outputs are different views of the same fixed model.
    table=m.tree.base.table.weight.detach().cpu().numpy()[nouns].astype('f8')
    views={'Table':probe.tree.unit(table)}
    for a,kind in zip(packets[:2],('Message','Key'),strict=True):
        v=probe.average(a[:1536],a[len(ids):],a[1536:len(ids)].reshape(64,768,-1),idx)
        views.update({kind+'-'+j:t for j,t in v.items()})
    assert base.state(m)==before and all(len(np.unique(z,axis=0))>=32 for z in views.values())
    return views,decoded


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,known,data,b=inputs(root)
    if mode=='preflight':return preflight(out,cfg,p,known,b,data)
    setup=out/'setup.json'
    saved=load(setup)
    assert saved.pop('observations') and saved==cfg
    verify=mode=='verify'
    order,y=probe.design()
    views,raw={},{}
    raw['inputs']=store(out,'inputs',dict(ids=data[0],pos=data[1]),verify)[0]
    for k in ARMS:
        blocks,decoded=run(p,k,data)
        row=views[k]=dict(reads=probe.reads(decoded,*data[:2]))
        raw[k]=store(out,k,dict(read=decoded),verify)[0]
        for label,x in blocks.items():
            row[label],a=probe.tree.view(x,order,y)
            n=k+'-'+label
            raw[n]=store(out,n,a,verify)[0]
        print(k,row['reads'],[round(row[k]['purity'],4)
              for k in ('Table','Message-Matched','Key-Matched')],flush=True)
    key=probe.decide(views,'Key')
    msg=probe.decide(views,'Message')
    s=dict(setup=digest(setup),views=views,raw=raw,key=key,message=msg,decision=key['decision'])
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(key,msg)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
