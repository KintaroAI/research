"""F331. Compare literal and geometric signatures on the fresh, fixed F328 panel."""
from pathlib import Path
import sys
import numpy as np
import torch
import lexicon_eval as lex
import lexicon_model as net
import widerate_data as data
import subword_breadth as tree
import subword_widerate as wide
import keyrate_codec as codec
import fresh_gallery as fg
import neighborhood_probe as q
from subword_common import HERE,bind,load,write,digest,observations
from subword_countwords import store

SPEC=HERE.parent/'tasks/00319-subword-neighborhood.json'
MODULES=sorted(set(tree.MODULES+list(data.MODULES)+['lexicon_model','lexicon_eval','subword_widerate',
     'subword_neighborhood','neighborhood_probe','fresh_gallery','test_subword_neighborhood',
     'subword_countwords','audit331','audit328','audit309']))


def inputs(root):
    p={i:root/f'exp_{i:05d}'/('001_'+s) for i,s in [
        (257,'corpus'),(263,'recursive'),(284,'adapt'),(286,'keyrate'),(310,'breadth'),(312,'widerate'),
        (326,'lexicon'),(328,'fresh')]}
    cfg=bind(p[257],SPEC,MODULES)
    assert '3090' in cfg['device'] and torch.get_num_threads()==3
    r,c={},{}
    for i in p:
        r[i]=load(p[i]/'verified.json')
        c[i]=load(p[i]/'setup.json')
        assert r[i]==load(p[i]/'scores.json') and r[i]['setup']==digest(p[i]/'setup.json')
        cfg[f'f{i}']=digest(p[i]/'verified.json')
        assert all(cfg['code'][k]==v for k,v in c[i]['code'].items() if k in cfg['code'])
    for i in p:
        for j in p:
            k=f'f{j}'
            if k in c[i]:assert c[i][k]==cfg[k]
    assert digest(p[328]/'panel.npz')==c[328]['panel'] and r[328]['decision']=='success'
    assert all(not z['hits'] for z in c[328]['history'][-1]['training'].values())
    assert digest(p[284]/'Synopsis.pt')==r[284]['training']['Synopsis']['weights']
    assert digest(p[263]/'Mean.pt')==r[263]['updates']['Mean']['weights']
    data.bind(p[286],p[310])
    assert digest(p[312]/'Synopsis-Fit48.bin')==r[312]['raw']['Synopsis-Fit48.bin']
    for k,v in r[326]['raw'].items():assert digest(p[326]/(k+'.npz'))==v
    for k,v in r[328]['raw'].items():assert digest(p[328]/(k+'.npz'))==v
    d=dict(np.load(p[328]/'panel.npz'))
    return cfg,p,d,r[328]['views']


@torch.no_grad()
def encode(ids,p):
    model,head=tree.endpoint('Synopsis',p[263],p[284],None,None)
    _,center,_,_=data.reference(p[310],'Synopsis')
    wire=tree.projection(head,tree.reader.send(model,ids.reshape(-1,16),16)[0])
    x=codec.normalize(codec.values(wire)-center)
    book=data.book(p[286],'Synopsis',48)
    fit=wide.encode(x,48,None,book)
    fields=dict(Fit=fit,Full=wire)
    for k in net.ARMS:
        z=np.load(p[326]/(k+'-weights.npz'))
        writer=net.Code(z['idf'])
        writer.load_state_dict({a:torch.from_numpy(z[a]) for a in z.files})
        raw=writer.emit(ids).reshape(-1,512)
        fields[k]=lex.write_scores(raw)
        if k=='Adjacent':fields['Soft']=raw
    return fields


def check(p,d,ref):
    q.controls(d)
    old=np.load(p[310]/'edits.npz')['ids'][0].reshape(-1,16)
    z=encode(old,p)
    full=np.load(p[310]/'Synopsis.npz')['wire'][:768]
    np.testing.assert_array_equal(full,z['Full'])
    np.testing.assert_array_equal(z['Fit'],np.fromfile(p[312]/'Synopsis-Fit48.bin','u1').reshape(-1,48)[:768])
    for k in net.ARMS:
        a=np.load(p[326]/(k+'.npz'))['wire16'][0].reshape(-1,18)
        np.testing.assert_array_equal(z[k],a)
        np.testing.assert_array_equal(lex.pack(lex.read(z[k])),a)
    for k in ('Counts','CountsRotate','Trigram'):
        src=np.load(p[328]/(k+'.npz'))
        v,trace=fg.scores(src['matrix'],d)
        assert ref[k]==v
        np.testing.assert_array_equal(src['trace'],trace)
    return observations(SPEC,{k:(0,v) for k,v in dict(panel=768,reference=3072,oracle=768,
                                                       null=768,aggregates=32,replay=1536).items()})


def field_count(ids):
    mat=np.zeros((2,768,768),'u1')
    for v in ids.reshape(2,768,32).transpose(2,0,1):
        mat+=v[:,:,None]==v[:,None]
    return mat.astype('f8')


def compare(p,stored,d,ref):
    views=dict(ref)
    agg={}
    traces={}
    def score(k,x=None,sim=None):
        if x is not None:
            x=x.reshape(2,768,-1).astype('f8')
            sim=x@x.swapaxes(1,2)
            if k in ('Adjacent','Rotated','Initial','Fit'):
                means=q.averages(x,d)
                agg[k]=q.average_score(means)
                traces[k+'Means']=means
        views[k],traces[k]=fg.scores(sim,d)
        print(k,[round(v['local']['estimate'],5) for v in views[k].values()],
              [round(v['precision'],5) for v in views[k].values()])
    for k in net.ARMS:score(k,lex.binary(lex.read(stored[k])))
    score('Soft',codec.normalize(stored['Soft'].astype('f8')))
    score('Full',codec.normalize(codec.values(stored['Full'])-data.reference(p[310],'Synopsis')[1]))
    fit,ids=codec.read(stored['Fit'],data.book(p[286],'Synopsis',48))
    score('Fit',fit)
    score('Literal',sim=field_count(ids))
    codes=stored['Adjacent'][:768]
    peak=float(np.unique(codes,axis=0,return_counts=True)[1].max()/768)
    decision=q.decisions(views,len(np.unique(lex.read(codes))),peak)
    return dict(views=views,aggregates=agg,**decision),traces


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    cfg,p,d,ref=inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        cfg['observations']=check(p,d,ref)
        return write(out/'setup.json',cfg)
    known=load(out/'setup.json')
    assert known.pop('observations') and known==cfg
    verify=mode=='verify'
    raw=encode(fg.clean_and_neutral(d),p)
    addr=store(out,'messages',raw,verify)[0]
    res,tr=compare(p,dict(np.load(out/'messages.npz')),d,ref)
    res.update(setup=digest(out/'setup.json'),messages=addr,traces=store(out,'traces',tr,verify)[0])
    print(res['decision'],res['checks'])
    if verify:assert res==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),res)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
