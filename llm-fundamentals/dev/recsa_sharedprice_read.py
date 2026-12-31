"""F546. Read visible and future costs from the same causal hidden states."""
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from recsa_assignment_rules import collapse
import recsa_pointer_model as pointer
import recsa_stream_read as old
import recsa_utility_model as utility

WORK = {'Recent':(127,32),'Three':(1367,352),'Two':(1112,320),'Quick':(1050,352),
        'Shared':(637,352),'Tail':(509,352),'Cosine':(382,224),'Pointer':(127,32)}
NAMES = tuple(WORK)
DIAGNOSTICS = ('Exchange','TailPrior')


class Meter:
    """Count F258 hidden and output rows, including every visible projection."""
    def __init__(self, lm):
        self.model = lm
        self.table = lm.table
        self.hidden_rows = self.output_rows = 0

    def hidden(self,x):
        self.hidden_rows += x.size(0)*x.size(1)
        return self.model.hidden(x)

    def read(self,x):
        self.output_rows += x.size(0)*x.size(1)
        return self.model.read(x)

    def check(self,n,name):
        counts = self.hidden_rows,self.output_rows
        assert counts == tuple(v*n for v in WORK[name]), (name,counts)
        return list(counts)


def joint(lm,q,y,passage=None):
    """Align each 32-ID tile with the hidden state immediately before its ID."""
    prefix = q if passage is None else np.column_stack((passage,q))
    tokens = torch.as_tensor(np.column_stack((prefix,y)),device='cuda',dtype=torch.long)
    start = 32 if passage is None else passage.shape[1]
    out = []
    assert len(q)%32 == 0 and q.shape[1] == 96 and y.shape[1] == 32
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for t in tokens.split(32):
            h = lm.hidden(lm.table(t[:,:-1]))
            tiles = []
            for i in range(start,t.shape[1],32):
                z = lm.read(h[:,i-1:i+31])
                logp = z.double().log_softmax(-1).gather(-1,t[:,i:i+32,None])
                tiles.append(-logp[...,0]/np.log(2.))
            out.append(torch.cat(tiles,1))
    joined = torch.cat(out).cpu().numpy()
    return joined[:,:-32],joined[:,-32:]


def prior(scorer,observed,reference,cosine):
    mean,scale,_,head,_ = scorer
    features = utility.features(observed,reference,cosine)
    tensor = torch.from_numpy(np.clip((features-mean)/scale,-8.,8.))
    return utility.predict(head,tensor)


def one(p,choice):
    # Duplicating one passage zeroes its comparison features. Undo the second
    # copy of its softmax mass, then apply the same .25 lower bound on Recent.
    np.testing.assert_allclose(p[:,1],p[:,2],rtol=0,atol=1.e-13)
    take = .75*p[:,1]/(.75-p[:,2])
    w = np.zeros((len(take),3))
    w[:,0] = 1-take
    w[np.arange(len(w)),choice+1] = take
    return w


def split(lm,scorer,name,q,y,records,cosine):
    obs,ref = old.visible(lm,records,q,'Single' if name == 'Quick' else 'Soft')
    w = prior(scorer,obs,ref,cosine)
    if name == 'Two':
        w = collapse(w)
    views = old.read(lm,q,y,records,name,w)
    return dict(observed=obs,reference=ref,w=w,read=views,cost=utility.issued(w,views))


def shared(lm,scorer,name,q,y,records,cosine):
    ref,recent = joint(lm,q,y)
    if name == 'Cosine':
        take = cosine.argmax(1)
        rows = np.arange(len(q))
        price,old_view = joint(lm,q,y,records[rows,take])
        # Only a single candidate is read. Only its assigned column has mass.
        obs = np.stack((price,price),1)
        views = np.stack((recent,old_view,old_view),1)
        identical = np.repeat(cosine[rows,take,None],2,axis=1)
        w = one(prior(scorer,obs,ref,identical),take)
    else:
        width = 64 if name == 'Tail' else 128
        left,a = joint(lm,q,y,records[:,0,-width:])
        right,b = joint(lm,q,y,records[:,1,-width:])
        obs,views = np.stack((left,right),1),np.stack((recent,a,b),1)
        w = prior(scorer,obs,ref,cosine)
    return dict(observed=obs,reference=ref,w=w,read=views,cost=utility.issued(w,views))


def copy_probability(lm,head,emb,q,y,records,cosine):
    batch = pointer.batch(dict(text=np.column_stack((q,y)),records=records,cos=cosine))
    gate,copy,forecast = [],[],[]
    for j,t in enumerate(batch['text'].split(32)):
        ix = slice(32*j,32*(j+1))
        words = batch['records'][ix]
        h,e,p,_ = pointer.read(lm,t)
        g,a = head(emb,h,e,t[:,95:-1],words,batch['cos'][ix])
        # Sum matching slots in FP64, accounting for repeated IDs.
        m = (a.double()*(words.flatten(1)[:,None]==t[:,-32:,None])).sum(2)
        rate = g.double().sigmoid()
        gate.append(rate)
        copy.append(m)
        forecast.append(-((1-rate)*p.exp()+rate*m).log2())
    return dict(zip(('gate','copy','cost'),(torch.cat(t).cpu().numpy()
                for t in (gate,copy,forecast)),strict=True))


@torch.no_grad()
def run(models,name,q,y,records,cosine,count=False):
    lm,_,scorer,head,emb = models
    assert name in NAMES and len(q)%32 == 0
    if count:
        lm = Meter(lm)
    if name == 'Recent':
        trace = dict(cost=old.future(lm,q,y))
    elif name == 'Pointer':
        trace = copy_probability(lm,head,emb,q,y,records,cosine)
    elif name in ('Shared','Tail','Cosine'):
        trace = shared(lm,scorer,name,q,y,records,cosine)
    else:
        trace = split(lm,scorer,name,q,y,records,cosine)
    if count:
        lm.check(len(q),name)
    return trace


def controls(traces):
    data = traces['Shared']
    return {'Exchange':utility.issued(data['w'][:,[0,2,1]],data['read']),
            'TailPrior':utility.issued(traces['Tail']['w'],data['read'])}
