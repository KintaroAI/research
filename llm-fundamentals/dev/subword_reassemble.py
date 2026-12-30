"""F390. Do forecasts between candidate parents help sort eight fragments?"""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,write
from subword_countwords import store
import subword_scales as scales
import subword_longpieces as old
import subword_sibling as base
import subword_open as reader
import reassemble_probe as task
import audit390

SPEC=HERE.parent/'tasks/00378-subword-reassemble.json'
MODULES=scales.MODULES+['audit390','subword_reassemble','test_subword_reassemble','reassemble_probe']
eq=np.testing.assert_array_equal


def inputs(root):
    q=root/'exp_00373/001_scales'
    p=root/'exp_00386/001_confirm'
    f=root/'exp_00257/001_corpus'
    cfg=bind(f,SPEC,MODULES)
    for i,path in [(373,q),(386,p)]:
        r=load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        assert load(path/'setup.json')['f257']==cfg['f257']
        cfg['f'+str(i)]=digest(path/'verified.json')
    r=load(q/'verified.json')
    for k in ['Both','Child']:
        assert r['training'][k]['steps']==12288
        assert digest(q/(k+'.pt'))==r['training'][k]['weights']
    assert digest(q/'Both-ShortContiguous.npz')==r['raw']['Both-ShortContiguous']
    h=r['results']['Both']
    assert h['read']['new']['exact']['estimate']>=.85
    assert h['panels']['ShortContiguous']['rates']['exact']>=.4
    assert h['panels']['LongContiguous']['methods']['Direct']['rates']['exact']>=.4
    src=load(p/'source.json')
    assert digest(p/'source.json')==load(p/'setup.json')['source']
    assert digest(p/'panel.npz')==src['panel'] and digest(p/'rows.json')==src['rows']
    rows=load(p/'rows.json')['active']
    assert len(set(x['doc'] for x in rows))==4096
    with np.load(p/'panel.npz') as z:w=z['active']
    assert w.shape==(4096,288)
    rng=np.random.default_rng(3901)
    rank=rng.permuted(np.tile(np.arange(8,dtype='u1'),(4096,1)),axis=1)
    val=stream(f,'validation')[:65536].reshape(-1,16)
    cfg.update(pieces=fingerprint(w),rank=fingerprint(rank),reference=fingerprint(val))
    return cfg,q,w,rank,val


def restore(root,q,k):
    m=scales.task.rel.fresh(root/'exp_00314/001_dose')
    m.load_state_dict(torch.load(q/(k+'.pt'),map_location='cpu',weights_only=True))
    return m.eval()


@torch.no_grad()
def compose(m,raw):
    # Only stored child packets enter the parent builder. Shape (batch,8,1024).
    n=len(raw)
    packets=reader.unpack(raw.reshape(n*8,-1),16,'cuda').reshape(n,8,2,256)
    children=packets[:,task.PAIRS].reshape(n*56,2,2,256)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        parents=m.tree.merge(children.reshape(n*112,2,256),2)
    return reader.pack(parents,16)


def cost(v,n,upper):
    # F371's four-piece view is only a reshape. Restore the actual sets.
    f,b,y=[z.reshape(n,-1,512) for z in v]
    def dot(x,z):return np.einsum('nid,njd->nij',x,z,dtype='f8')
    score=dot(f,y)+dot(y,b)
    i,j=(task.BEFORE,task.AFTER) if upper else task.PAIRS.T
    return task.integer(score[:,i,j])


@torch.no_grad()
def measure(m,ids,low,high,both,check):
    n=len(ids)
    x=reader.send(m.tree,ids.reshape(n*8,16),16)[0]
    words=reader.receive(m.tree,x,16,1)[1].reshape(ids.shape)
    child=cost(old.vectors(m,x,low,False),n,False)
    if check:
        assert (words==ids).all(2).mean()>=.99
        altered=ids.copy()
        altered[:,1]=(altered[:,1]+1)%10000
        changed=reader.send(m.tree,altered.reshape(n*8,16),16)[0]
        diff=(changed!=x).any(1).reshape(n,8)
        eq(diff,np.broadcast_to(np.arange(8)==1,(n,8)))
        if both:
            delta=(compose(m,changed.reshape(n,8,-1))!=compose(m,x.reshape(n,8,-1))).any(1).reshape(n,56)
            touched=(task.PAIRS==1).any(1)
            eq(delta,np.broadcast_to(touched,delta.shape))
    if not both:return dict(child=child,readChild=words)
    parents=[]
    # Fixed batch size. No true ranks or text in this loop.
    for block in x.reshape(n,8,-1).reshape(-1,32,8,x.shape[1]):
        packet=compose(m,block)
        parents.append(cost(old.vectors(m,packet,high,False),len(block),True))
    return dict(low=child,high=np.concatenate(parents),readBoth=words)


@torch.no_grad()
def evaluate(root,q,w,rank,val,check):
    selection=slice(0,256) if check else slice(256,None)
    a={k:dict(ids=task.panel(w[selection],rank[selection],gap),rank=rank[selection])
       for k,gap in [('Touch',0),('Gap',16)]}
    for k in ('Child','Both'):
        m=restore(root,q,k)
        before=base.state(m)
        low=base.gpu(base.values(reader.send(m.tree,val,16)[0]))
        high=base.gpu(base.values(old.write32(m,val.reshape(-1,32))))
        if check and k=='Both':
            prior=root/'exp_00359/001_ordering'
            assert load(q/'setup.json')['f359']==digest(prior/'verified.json')
            assert load(prior/'verified.json')['raw']['Contiguous']==digest(prior/'Contiguous.npz')
            with np.load(prior/'Contiguous.npz') as z:ids=z['ids']
            x=reader.send(m.tree,ids.reshape(-1,16),16)[0]
            score=old.task.crossing(*old.vectors(m,x,low,False),False)
            with np.load(q/'Both-ShortContiguous.npz') as z:eq(score,z['links'])
        for name,v in a.items():
            v.update(measure(m,v['ids'],low,high,k=='Both',check))
            print(k,name,'encoded',flush=True)
        assert base.state(m)==before
    for name,v in a.items():
        v['choices']=task.solve(v['child'],v['low'],v['high'])
        if check:eq(v['choices'],audit390.solve(v))
    return a


def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,q,w,rank,val=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        task.controls()
        evaluate(root,q,w,rank,val,True)
        items=dict(archives=2,windows=len(w),levels=2,copy=2,isolate=2,previous=1,
                   paths=len(task.PATHS),pilot=len(task.NAMES),decisions=8)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in items.items()})
        return write(setup,cfg)
    source=load(setup)
    assert source.pop('observations') and source==cfg
    verify=mode=='verify'
    raw,results={},{}
    for name,a in evaluate(root,q,w,rank,val,False).items():
        raw[name]=store(out,name,a,verify)[0]
        item=task.summary(a)
        item['intact']={k:int((a['ids']==a['read'+k]).all(2).sum()) for k in ['Child','Both']}
        results[name]=item
        print(name,item['decision'],{k:r['exact'] for k,r in item['methods'].items()},flush=True)
    r=dict(setup=digest(setup),raw=raw,panels=results,decision=results['Touch']['decision'])
    if verify:assert r==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),r)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
