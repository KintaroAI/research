"""F356. Compare a parent key with the keys obtained from its reconstructed children."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,write
from subword_countwords import store
import subword_sibling as base
import subword_open as reader
import subword_placement as prev
import carriage_probe as task

SPEC=HERE.parent/'tasks/00344-subword-carriage.json'
MODULES=prev.MODULES+['carriage_probe','test_subword_carriage','subword_carriage','audit356']
ARMS=('Copy','Unpaired','Paired','Detach')
PIN='a25845d33365d111e848be8ea4cdac9679c012f0da39d1eeac85748d0e375b9f'


def inputs(root):
    c,p,_,data,_=prev.inputs(root)
    q=p[353]=root/'exp_00353/001_placement'
    setup=load(q/'setup.json')
    assert setup.pop('observations') and c==setup
    s=load(q/'verified.json')
    assert load(q/'scores.json')==s and s['setup']==digest(q/'setup.json') and digest(q/'verified.json')==PIN
    for name,sha in s['raw'].items():assert digest(q/(name+'.npz'))==sha
    with np.load(q/'inputs.npz') as raw:
        np.testing.assert_array_equal(raw['ids'],data[0])
        np.testing.assert_array_equal(raw['pos'],data[1])
    background=stream(p[257],'validation')[:64*768].reshape(768,64)
    x,pos,slots=task.panel(data,background)
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(terms=c['terms'],f353=PIN,ids=fingerprint(x),pos=fingerprint(pos))
    return cfg,p,data[0][1536:],x,pos,slots


@torch.no_grad()
def project(m,wire):
    x=base.values(wire)
    return m.key(base.gpu(x)).half().cpu().numpy()


@torch.no_grad()
def compose(m,x,pos):
    # Save only the two requested parents. Restore from those bytes.
    lower,upper=[],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in reader.padded(x).split(32):
            _,_,half,whole=m.tree.tree(batch)
            lower.append(half)
            upper.append(whole)
    low=reader.pack(torch.cat(lower),16).reshape(len(x),2,-1)
    return {32:task.take(low,pos//32),64:reader.pack(torch.cat(upper),16)}


@torch.no_grad()
def openwire(m,w,length):
    assert len(w)%32==0 and length in (32,64)
    h,a=[],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for packet in np.split(w,len(w)//32):
            x=reader.unpack(packet,16,'cuda')
            if length==64:x=m.tree.expand(x,3)
            x=m.tree.expand(x,2)
            h.append(x)
            a.append(m.tree.read(m.tree.expand(x,1)).argmax(-1).reshape(32,length))
    return reader.pack(torch.cat(h),16),torch.cat(a).cpu().numpy().astype('<u2')


def qualify(cfg,p,edits,x,pos,slots):
    task.controls()
    assert (pos//16==slots).all()
    rem=(np.arange(4)!=slots[:,None])
    leaves=x.reshape(-1,4,16)
    np.testing.assert_array_equal(leaves[rem].reshape(64,-1),np.tile(
                                  leaves[:768][rem[:768]].ravel(),(64,1)))
    np.testing.assert_array_equal(task.take(leaves,slots),edits)
    for k in ARMS:
        m=prev.reopen(p,k)
        _,key,_=prev.send(m,edits)
        with np.load(p[353]/(k+'-Key-Matched.npz')) as q:
            np.testing.assert_array_equal(task.groups(key),q['data'])
        text=x[:64]
        parent=compose(m,text,pos[:64])
        reference=reader.send(m.tree,text,16)[0]
        np.testing.assert_array_equal(parent[64],reference)
        for a,b in zip(openwire(m,parent[64],64),reader.receive(m.tree,reference,16,3),strict=True):
            np.testing.assert_array_equal(a,b)
        half=task.take(text.reshape(64,2,32),pos[:64]//32)
        revived,written=openwire(m,parent[32],32)
        assert (written==half).mean()>.9 and len(revived)==128
        print(k,'matched F353 and 64-ID reference',flush=True)
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
        passages=len(x),sources=4,packets=256,slots=4,pooling=2,scenarios=7).items()})


def main(mode,out,root):
    cfg,p,edits,x,pos,slots=inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,p,edits,x,pos,slots)
        return write(setup,cfg)
    ref=load(setup)
    assert ref.pop('observations') and ref==cfg
    verify=mode=='verify'
    views,raw={},{}
    def record(k,a):raw[k]=store(out,k,a,verify)[0]
    record('inputs',dict(ids=x,pos=pos))
    order,labels=task.prev.design()
    for k in ARMS:
        m=prev.reopen(p,k)
        before=base.state(m)
        row=views[k]={}
        for length,wire in compose(m,x,pos).items():
            prefix=str(length)
            children,read=openwire(m,wire,length)
            ids=task.take(x.reshape(len(x),-1,length),pos//length)
            local=pos%length
            row['read'+prefix]=task.reads(read,ids,local)
            record(k+'-'+prefix,dict(read=read))
            keys=project(m,children).reshape(len(x),-1,128)
            pooled=task.reduce(base.values(wire),project(m,wire),keys,local//16)
            for part,value in pooled.items():
                name=prefix+'-'+part
                v=task.groups(value)
                assert np.isfinite(v).all() and len(np.unique(v,axis=0))==64
                row[name],a=task.prev.tree.view(v,order,labels)
                record(k+'-'+name,a)
            print(k,length,row['read'+prefix],[round(row[prefix+'-'+name]['purity'],4)
                                                 for name in task.MODES],flush=True)
        assert base.state(m)==before
    tests={f'{n}-{j}':task.verdict(views,n,j) for n in (32,64) for j in task.MODES}
    s=dict(setup=digest(setup),views=views,raw=raw,tests=tests,decision=tests['64-Reopen']['decision'])
    if verify:assert s==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),s)
    print(s['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
