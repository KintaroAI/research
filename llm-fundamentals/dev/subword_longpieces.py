"""F371. Compare a directional head on the parent and its two children."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from subword_common import HERE,bind,digest,load,write,observations,fingerprint
from subword_countwords import store
from subword_carriage import compose,openwire
import longpiece_probe as task
import subword_ordering as old
import subword_sibling as base
import subword_open as reader

SPEC=HERE.parent/'tasks/00359-subword-longpieces.json'
MODULES=old.MODULES+['audit359','subword_carriage','carriage_probe',
                     'subword_longpieces','longpiece_probe','test_subword_longpieces','audit371']


def inputs(root):
    expected,p,val,original=old.inputs(root)
    q=root/'exp_00359/001_ordering'
    s=load(q/'verified.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    check=load(q/'setup.json')
    assert check.pop('observations') and expected==check
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f359=digest(q/'verified.json'),validation=fingerprint(val))
    panels={}
    with np.load(p[348]/'panel.npz') as z:
        w=z['windows'][z['arrival'].ravel()[512:]]
    for name,gap in (('Contiguous',0),('Gap',16)):
        for k in [name,name+'-Split']:assert digest(q/(k+'.npz'))==s['raw'][k]
        with np.load(q/(name+'.npz')) as z:
            for j,v in original[name].items():np.testing.assert_array_equal(z[j],v)
        a=task.prepare(w,original[name]['perm'],gap)
        src=np.take_along_axis(a['ids'],a['perm'].argsort(1)[:,:,None],1)
        for j in range(4):
            b=32+j*(32+gap)
            np.testing.assert_array_equal(src[:,j],w[:,b:b+32])
        panels[name]=a
    cfg['parts']={k:fingerprint(v['ids']) for k,v in panels.items()}
    m=old.reopen(p,'Split')
    cfg['weights']=base.state(m)
    return cfg,m,panels,val,q,original


@torch.no_grad()
def write32(m,text):
    # A 64-token group is used only for batching. No merge across 32s.
    a=[]
    for batch in reader.padded(text.reshape(-1,64)).split(32):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            leaf=m.tree.encode(batch.reshape(-1,8))
            a.append(m.tree.merge(m.tree.merge(leaf,1),2))
    return reader.pack(torch.cat(a),16)[:len(text)]


@torch.no_grad()
def vectors(m,w,ref,children):
    x=base.gpu(base.values(w))
    norm=ref.mean(0)
    inv=torch.rsqrt((ref-norm).square().mean(0)+1e-6)
    y=F.normalize((x-norm)*inv,dim=-1)
    idx=torch.arange(len(x),device=x.device)^1
    direct,reverse=m.predict(x),m.predict(x[idx])[idx]
    f=torch.where((idx%2==1)[:,None],direct,reverse)
    b=torch.where((idx%2==1)[:,None],reverse,direct)
    return [a.cpu().numpy().reshape(-1,4,2 if children else 1,512) for a in (f,b,y)]


def qualify(cfg,m,panels,val,q,original):
    task.controls()
    ref=base.gpu(base.values(reader.send(m.tree,val,16)[0]))
    for k in panels:
        historic=original[k]
        w=reader.send(m.tree,historic['ids'].reshape(-1,16),16)[0]
        z=task.crossing(*vectors(m,w,ref,False),False)
        with np.load(q/(k+'-Split.npz')) as a:
            np.testing.assert_array_equal(z,a['StudentSplit'])
            np.testing.assert_array_equal(task.task.solve(z)[0],task.task.solve(a['StudentSplit'])[0])
        print(k,'matched student',flush=True)
    text=val[:256].reshape(64,64)
    w=write32(m,text.reshape(128,32))
    for side in (0,1):
        v=compose(m,text,np.full(64,side*32))
        np.testing.assert_array_equal(w[side::2],v[32])
        changed=text.copy()
        part=changed.reshape(64,2,32)[:,1-side]
        part[:]=(part+7)%10000
        new=write32(m,changed.reshape(128,32))
        np.testing.assert_array_equal(new[side::2],w[side::2])
        assert np.all((new[1-side::2]!=w[1-side::2]).any(1))
    child,ids=openwire(m,w,32)
    assert (ids==text.reshape(128,32)).mean()>.95
    ref32=base.gpu(base.values(w))
    for signal,r,j in [(w,ref32,False),(child,ref,True)]:
        assert np.isfinite(task.crossing(*vectors(m,signal,r,j),j)).all()
    assert base.state(m)==cfg['weights']
    cfg['observations']=observations(SPEC,{k:(0,n) for k,n in dict(
        panels=2,validation=val.size,methods=5,isolation=len(text),gates=8,shapes=8192).items()})


def score(m,a,left,right):
    text=a['ids'].reshape(-1,32)
    emitted=reader.send(m.tree,text.reshape(-1,16),16)[0]
    parent=write32(m,text)
    recovered,restored=openwire(m,parent,32)
    again=reader.send(m.tree,restored.reshape(-1,16),16)[0]
    mask=(restored==text).all(1)
    pairs=np.repeat(mask,2)
    np.testing.assert_array_equal(again[pairs],emitted[pairs])
    raw=dict(**a,read=restored.reshape(a['ids'].shape))
    for k,wire in [('Original',emitted),('Direct',parent),('Reopen',recovered),('Reencode',again)]:
        children=k!='Direct'
        v=vectors(m,wire,left if children else right,children)
        raw[k]=task.crossing(*v,children)
        if k=='Original':raw['Displaced']=task.crossing(*v,True,True)
        assert np.isfinite(raw[k]).all()
    return raw,task.measure(raw)


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,m,parts,val,*args=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,m,parts,val,*args)
        return write(setup,cfg)
    c=load(setup)
    assert c.pop('observations') and c==cfg
    replay=mode=='verify'
    left=base.gpu(base.values(reader.send(m.tree,val,16)[0]))
    right=base.gpu(base.values(write32(m,val.reshape(-1,32))))
    panels,raw={},{}
    for k,a in parts.items():
        arrays,panels[k]=score(m,a,left,right)
        raw[k]=store(out,k,arrays,replay)[0]
        print(k,{j:v['count'] for j,v in panels[k]['methods'].items()},flush=True)
    assert base.state(m)==cfg['weights']
    tests=panels['Contiguous']['tests']
    s=dict(setup=digest(setup),panels=panels,raw=raw,decision=tests['Reopen']['decision'],
           second=tests['Reencode']['decision'])
    if replay:assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['decision'],s['second'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
