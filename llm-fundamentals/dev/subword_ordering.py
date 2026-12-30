"""F359. Infer chronology from four summary messages with no position input."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from subword_common import HERE,bind,digest,load,observations,stream,write,fingerprint
from subword_countwords import store
import subword_relative as prev
import subword_sibling as base
import ordering_probe as task

SPEC=HERE.parent/'tasks/00347-subword-ordering.json'
MODULES=prev.MODULES+['ordering_probe','subword_ordering','test_subword_ordering','audit359']
ARMS=('Ordered','Coin','Mixed','Sibling','Noise','Split')


def inputs(root):
    ref,p,*_=prev.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    for n,name in ((354,'relative'),(348,'gap')):
        q=p[n]=root/f'exp_{n:05d}'/('001_'+name)
        c=load(q/'setup.json')
        s=load(q/'verified.json')
        assert s==load(q/'scores.json') and digest(q/'setup.json')==s['setup']
        assert c['f257']==cfg['f257'] and c.pop('observations')
        cfg['f'+str(n)]=digest(q/'verified.json')
        if n==354:
            assert c==ref and not s.get('stopped')
            for k in ARMS:assert digest(q/(k+'.npz'))==s['raw'][k]
        else:
            assert c['source']==digest(q/'source.json')
            src=load(q/'source.json')
            assert digest(q/'panel.npz')==src['panels']['source']
            assert digest(q/'rows.json')==src['rows']
            assert len(set(t['doc'] for t in load(q/'rows.json')))==8704
    with np.load(p[348]/'panel.npz') as z:
        ix=z['arrival'].ravel()
        np.testing.assert_array_equal(np.sort(ix),np.arange(8704))
        assert len(ix[512:])==8192 and not np.intersect1d(ix[512:],ix[:512]).size
        windows=z['windows'][ix[512:]]
    vocab=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    panels=dict(task.panels(windows,vocab))
    validation=stream(p[257],'validation')[:65536].reshape(4096,16)
    cfg.update(panels={k:{j:fingerprint(v) for j,v in row.items()} for k,row in panels.items()},
               validation=fingerprint(validation),counts={k:len(v['ids']) for k,v in panels.items()})
    return cfg,p,validation,panels


def reopen(p,k):
    if k in ('Sibling','Mixed'):return prev.prev.reopen(p,k).eval()
    split=k in prev.task.ARMS
    q=p[354 if split else 345]
    model=(prev.task if split else prev.net).fresh(p[314])
    path=q/(k+'.pt')
    assert digest(path)==load(q/'verified.json')['training'][k]['weights']
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval()


@torch.no_grad()
def packet(m,ids):
    def send(tree):return base.reader.send(tree,ids.reshape(-1,16),16)[0]
    wire=send(m.tree)
    x=base.gpu(base.values(wire))
    y=base.gpu(base.values(send(m.teacher)))
    index=torch.arange(len(x),device=x.device)^1
    direct=m.predict(x)
    rev=m.predict(x[index])[index]
    # F354's first entry is a query for the following fragment, second for the preceding.
    even=index%2==1
    f=torch.where(even[:,None],direct,rev)
    b=torch.where(even[:,None],rev,direct)
    return dict(x=x,y=y,f=f,b=b,direct=direct,rev=rev),wire


def qualify(cfg,p,val,panels):
    task.controls()
    for name,data in panels.items():
        q=data['perm']
        np.testing.assert_array_equal(np.sort(q,axis=1),np.tile(np.arange(4),(len(q),1)))
        assert np.unique(q,axis=0).shape==(24,4)
        assert all(np.bincount(z,minlength=4).min()>.12*len(q) for z in q.T)
        print(name,len(q),'stories')
    for k in ARMS:
        m=reopen(p,k)
        before=base.state(m)
        with np.load(p[354]/(k+'.npz')) as z:
            d,w=packet(m,z['ids'])
            for j,a in [('pred',d['direct']),('reverse',d['rev']),('other',prev.net.targets(d['y']))]:
                np.testing.assert_array_equal(a.cpu().numpy(),z[j])
            h=prev.gate.prior.dt.score(z['pred'],z['reverse'],z['other'])
            a=load(p[354]/'verified.json')['assignment'][k]['scores']
            assert prev.gate.interval(h['balanced'],z['keep'])==a['balanced']
            np.testing.assert_array_equal(d['f'][::2].cpu().numpy(),z['pred'][::2])
            np.testing.assert_array_equal(d['b'][::2].cpu().numpy(),z['reverse'][::2])
        a,_=packet(m,val)
        b,_=packet(m,val[::-1].copy())
        for j in ('x','y','f','b'):assert torch.equal(a[j],b[j].flip(0))
        assert base.state(m)==before
        print(k,'original request directions match',flush=True)
    cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(
                stories=8192,models=6,rows=4096,mappings=24,ties=3,cases=5).items()})


def scoring(a,reference,arm,source):
    def parts(x):return x.cpu().numpy().reshape(-1,4,512)
    norm=reference[source].mean(0)
    inv=torch.rsqrt((reference[source]-norm).square().mean(0)+1e-6)
    y=parts(F.normalize((a[source]-norm)*inv,dim=-1))
    f,b=(parts(a[k]) for k in ('f','b'))
    scores=task.edges(f,b,y)
    if arm!='Ordered':return scores
    scores['Cosine']=np.einsum('nid,njd->nij',y,y,dtype=np.float64)
    scores['Displaced']=task.edges(np.roll(f,-1,0),np.roll(b,-1,0),y)['Full']
    u,v=[np.broadcast_to(reference[k].mean(0).cpu().numpy(),f.shape) for k in ('f','b')]
    scores['Average']=task.edges(u,v,y)['Full']
    return scores


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,val,panels=inputs(root)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,p,val,panels)
        return write(setup,cfg)
    saved=load(setup)
    assert saved.pop('observations') and cfg==saved
    verify=mode=='verify'
    keys=dict(Teacher='y',Student='x')
    raw,reads,mats={},{},{}
    def record(name,data):raw[name]=store(out,name,data,verify)[0]
    for name,row in panels.items():
        record(name,row)
        reads[name]={}
        mats[name]={j:{} for j in keys}
    for k in ARMS:
        m=reopen(p,k)
        start=base.state(m)
        ref,_=packet(m,val)
        for name,row in panels.items():
            ids=row['ids']
            a,w=packet(m,ids)
            pieces=base.reader.receive(m.tree,w,16,1)[1]
            exact=(pieces==ids.reshape(-1,16)).all(1)
            reads[name][k]=float(exact.mean())
            log=dict(pieces=pieces)
            for label,src in keys.items():
                scores=scoring(a,ref,k,src)
                for method,x in scores.items():
                    assert np.isfinite(x).all()
                    key=k if method=='Full' else k+'Delta' if method=='Delta' else method
                    assert key not in mats[name][label]
                    mats[name][label][key]=x
                    log[label+key]=x
            record(name+'-'+k,log)
        assert base.state(m)==start
        print(k,'encoded and replayed',flush=True)
    results={name:{key:task.judge(reads[name]['Ordered'],v,panels[name]['perm'])
                   for key,v in versions.items()} for name,versions in mats.items()}
    s=dict(setup=digest(setup),raw=raw,results=results,reads=reads,
           decision=results['Contiguous']['Teacher']['decision'])
    if verify:assert load(out/'scores.json')==s
    write(out/('verified.json' if verify else 'scores.json'),s)
    for name,v in results.items():
        print(name,v['Teacher']['decision'],{k:round(t['rates']['exact'],4)
                                             for k,t in v['Teacher']['views'].items()})


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
