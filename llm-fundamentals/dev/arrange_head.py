"""F379. Estimate a fragment's likely stage, then test the value of links."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ordering_probe as order
from subword_common import Step,cosine

ARMS=('Stage','Link','Random')
N=262144
B=256
STEPS=4*N//B
PATHS=order.PATHS.astype('i8')


def eligible(text,vocab):
    middle=np.array([b'\n\n' in s for s in vocab])
    begin=np.array([s.startswith(b'\n') for s in vocab])
    end=np.array([s.endswith(b'\n') for s in vocab])
    return ~(middle[text].any(1)|(end[text[:,:-1]]&begin[text[:,1:]]).any(1))


def subset(x):
    return x.reshape(len(x),112)[:,32*np.arange(4)[:,None]+np.arange(16)]


def draw(train,vocab,verify=False):
    starts={}
    rng=np.random.default_rng(3791)
    while len(starts)<N:
        p=rng.integers(len(train)-111,size=32768)
        x=train[p[:,None]+np.arange(112)]
        keep=eligible(x,vocab)
        if verify:
            actual=[b'\n\n' not in b''.join(vocab[i] for i in r) for r in x]
            np.testing.assert_array_equal(keep,actual)
        starts.update(dict.fromkeys(p[keep]))
    start=np.fromiter(starts,dtype='i8',count=N)
    data=train[start[:,None]+np.arange(112)]
    ids=subset(data)
    wrong=np.random.default_rng(3792).integers(24,size=N)
    rng=np.random.default_rng(3793)
    steps=np.stack([rng.permutation(N) for _ in range(4)]).reshape(STEPS,B)
    if verify:
        assert np.unique(start).size==N and np.bincount(wrong).min()>N*.04
        assert eligible(data,vocab).all()
        for k in range(4):
            np.testing.assert_array_equal(ids[:,k],data[:,k*32:k*32+16])
        for j in (16,48,80):data[:,j:j+16]=65535
        np.testing.assert_array_equal(ids,subset(data))
        for row in steps.reshape(-1,N):np.testing.assert_array_equal(np.sort(row),np.arange(N))
    return start,ids,wrong,steps


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,256),nn.SiLU(),nn.Linear(256,132))
        self.register_buffer('paths',torch.from_numpy(PATHS),persistent=False)
        self.register_buffer('slots',torch.arange(4),persistent=False)

    def terms(self,x):
        u,q,k=self.ff(x).float().split((4,64,64),dim=-1)
        position=u[:,self.paths,self.slots].sum(2)
        pair=(q@k.transpose(1,2)).float()/8
        links=pair[:,self.paths[:,:3],self.paths[:,1:]].sum(2)
        return position,links


def make(device):
    torch.manual_seed(3794)
    return Head().to(device)


def update(m,k,table,wrong,batch):
    def objective(model,index):
        x=table.index_select(0,index).float()
        y=wrong.index_select(0,index) if k=='Random' else torch.zeros_like(index)
        a,b=model.terms(x)
        s=a if k=='Stage' else a+b
        return F.cross_entropy(s,y),(s.argmax(1)==y).float().mean()
    return Step(m,batch,objective)


def schedule():
    return cosine(STEPS,128,.001)


def scores(output,arm):
    # Use FP64 for order comparisons, including near-ties.
    y=output.astype('f8')
    u,q,k=np.split(y,(4,68),axis=2)
    a=u[:,PATHS,np.arange(4)].sum(2)
    if arm=='Stage':return {arm:a}
    def links(z):
        pair=np.einsum('nid,njd->nij',q,z)/8
        return pair[:,PATHS[:,:3],PATHS[:,1:]].sum(2)
    b=links(k)
    out={arm:a+b}
    if arm=='Link':out.update(Place=a,Edge=b,Wrong=a+links(np.roll(k,-1,axis=0)))
    return out


def mark(scores,perm):
    assert np.isfinite(scores).all()
    path=PATHS[scores.argmax(1)]
    tie=(scores==scores.max(1,keepdims=True)).sum(1)>1
    m=order.mark(path,tie,perm)
    return {k:float(v.mean()) for k,v in m.items()},m['exact']


def rule(exact,edges,gain,low):
    if exact<.12 or edges<.32 or gain<.02:return 'negative'
    return 'success' if low>0 else 'inconclusive'


def decision(results,hit):
    link=results['Link']
    effects={k:order.interval(hit['Link'].astype('f8')-hit[k])
             for k in ('Stage','Split','Random','Wrong')}
    diff=min(effects[k]['mean'] for k in ('Stage','Split'))
    low=min(v['ci95'][0] for v in effects.values())
    return rule(link['exact'],link['edges'],diff,low),effects


def controls():
    a=np.zeros((24,4,132),dtype='f4')
    a[:,:,:4]=np.eye(4)[PATHS]
    a[:,:,4:8]=np.eye(4)[PATHS]
    a[:,:,68:72]=np.roll(np.eye(4),1,axis=0)[PATHS]
    a[PATHS==0,68:72]=0
    for z in ('Stage','Link'):
        for name,s in scores(a,z).items():
            if name!='Wrong':assert mark(s,PATHS)[1].all()
    t,w=mark(np.zeros((24,24)),PATHS)
    assert t['tied']==1 and w.sum()==1
    m=make('cpu')
    x=torch.randn(1,4,512)
    for k in ('Stage','Link'):
        v=m.ff(x[:,PATHS].reshape(24,4,512)).detach().numpy()
        s=scores(v,k)[k]
        picked=PATHS[np.arange(24)[:,None],PATHS[s.argmax(1)]]
        np.testing.assert_array_equal(picked,np.tile(picked[0],(24,1)))
        z,u=m.terms(x[:,PATHS].reshape(24,4,512))
        np.testing.assert_allclose((z if k=='Stage' else z+u).detach().numpy(),s,atol=2.e-6)
    assert rule(.12,.32,.02,.001)=='success' and rule(.12,.32,.02,0)=='inconclusive'
    for i in range(3):
        args=[.12,.32,.02,.001]
        args[i]-=.001
        assert rule(*args)=='negative'
