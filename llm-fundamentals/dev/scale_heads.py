"""F373. Reuse a single pair of directional maps at two tree resolutions."""
import numpy as np
import torch
import relative_heads as rel
import sibling_tree as net
from subword_common import Step,cosine

WEIGHT={'Child':0.,'Both':.5,'Parent':1.}
STEPS=12288
CHECKS=(0,512,2048,4096,8192,STEPS)


def complete(x,vocab):
    internal=np.array([b'\n\n' in t for t in vocab])
    last=np.array([t.endswith(b'\n') for t in vocab])
    first=np.array([t.startswith(b'\n') for t in vocab])
    return ~(internal[x].any(1)|(last[x[:,:-1]]&first[x[:,1:]]).any(1))


def schedule(train,vocab,verify=False):
    rng=np.random.default_rng(3731)
    n=16*STEPS
    starts={}
    while len(starts)<n:
        proposal=rng.integers(len(train)-127,size=32768)
        ids=train[proposal[:,None]+np.arange(128)]
        accept=complete(ids,vocab)
        if verify:
            assert np.array_equal(accept,np.fromiter((b'\n\n' not in b''.join(vocab[j] for j in r)
                                                       for r in ids),bool))
        starts.update(dict.fromkeys(proposal[accept]))
    starts=np.fromiter(starts,dtype='i8',count=n)
    text=train[starts[:,None]+np.arange(128)].reshape(-1,64).copy()
    rng=np.random.default_rng(3732)
    pos=rng.random(text.shape,dtype='f4').argsort(axis=1)[:,:8]
    noise=rng.integers(10000,size=pos.shape,dtype='<u2')
    edited=text.copy()
    np.put_along_axis(edited,pos,noise,axis=1)
    if verify:
        assert len(np.unique(starts))==n and (np.diff(np.sort(pos,axis=1),axis=1)>0).all()
        np.testing.assert_array_equal(np.take_along_axis(edited,pos,axis=1),noise)
        mask=np.ones(text.shape,dtype=bool)
        np.put_along_axis(mask,pos,False,axis=1)
        assert (edited[mask]==text[mask]).all()
    data=np.column_stack([text,edited]).reshape(STEPS,32,128)
    return starts,data,cosine(STEPS,256,.00005)


def encode(tree,natural):
    low=net.branches(tree,natural)
    high=tree.merge(low.reshape(-1,2,256),2).reshape(-1,512)
    return low,high


def compare(m,h,y):
    keys=m.key(h.float()).reshape(-1,2,128)
    f,b=m.at(keys,False),m.at(keys,True)
    pair=rel.old.contrast(keys,False)
    loss=1-(f*net.align(y,False)).sum(-1).mean()
    extra=rel.binary(f,b,y,y.new_zeros(len(y)//4))
    return .1*pair+loss+extra,pair,loss,extra


def objective(m,batch,arm):
    rec,*aux=m.tree.objective(batch[:,64:].contiguous())
    natural=batch[:,:64].contiguous()
    x,z=encode(m.tree,natural)
    with torch.no_grad():
        t,u=[net.targets(v) for v in encode(m.teacher,natural)]
    child,*a=compare(m,x,t)
    parent,*b=compare(m,z,u)
    alpha=WEIGHT[arm]
    return rec+(1-alpha)*child+alpha*parent,rec,child,parent,*a,*b,*aux


class Update(net.Update):
    def __init__(self,m,batch,arm):
        Step.__init__(self,m,batch,lambda model,x:objective(model,x,arm))


def rule(high,child,gain,delta,fresh,intact,lower,floor):
    if (high<.4 or child<.45 or gain<.15-1e-12 or delta<-.10-1.e-12 or
        fresh<.85 or intact<.95):return 'negative'
    return 'success' if lower>0 and floor>-.10 else 'inconclusive'


def controls():
    args=[.4,.45,.15,-.1,.85,.95,.001,-.099]
    assert rule(*args)=='success'
    for i in range(len(args)):
        z=args.copy()
        z[i]-=.01
        assert rule(*z)==('negative' if i<6 else 'inconclusive')
    a=np.array([[0,1,2],[3,2,1],[0,2,0],[1,2,0],[0,1,0],[2,0,1]])
    np.testing.assert_array_equal(complete(a,[b'a',b'x\n',b'\ny',b'\n\n']),
                                  [False,False,True,False,True,True])
