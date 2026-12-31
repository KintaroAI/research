"""F475. A retrieved passage can recommend one name, or offer its distribution."""
import numpy as np
import torch

from recsa_absolute import initial
from recsa_permission import standard,explain
from recsa_budget import order
from recsa_splice import CENTER
from recsa_types import STOP,splice


MODES = ('Vote','Broad','Single','Whole')
POINT = ('Vote','Single')
RICH = ('Vote','Broad')


def ordinary(stream,hist):
    words = stream[:120*16385].reshape(120,16385)
    recent,copy = [],[]
    for i,row in enumerate(words):
        a,b = splice(row,dict(pos=hist['pos'][i]))
        np.testing.assert_array_equal(row[STOP+1],hist['target'][i])
        recent.append(a)
        copy.append(b)
    return np.vstack(recent),np.vstack(copy),hist['pos'].ravel()>=0


def context(name,story,hist,text):
    if name=='ordinary':
        return ordinary(text,hist)
    recent,copy = [story[name+'_'+k+'_ids'].reshape(-1,1024) for k in ('Recent','Copy')]
    return recent,copy,np.ones(len(copy),bool)


def extract(a,b,candidate,recent,lex):
    """Two conditional scores and five flags, all visible at prediction time."""
    ix = torch.arange(len(candidate))
    flag = torch.as_tensor(lex>0)
    indexes = torch.as_tensor(candidate.astype('i8'))
    out = []
    for p in (a,b):
        total = p[:,flag].sum(1)
        out.append((p[ix,indexes]/total).log())
        out.append(p.masked_fill(~flag,-1).argmax(1)==indexes)
    covered = lex[recent]==candidate[:,None]
    for sl in [slice(-32,None),slice(-512,-32),slice(None,-512)]:
        out.append(torch.as_tensor(covered[:,sl].any(1)))
    result = torch.stack(out,1)
    result[indexes==0] = 0.
    return result


def distributions(raw,w,flag):
    a,b = torch.as_tensor(raw).view(torch.bfloat16).double().softmax(-1)
    common,broad = explain(a,b,torch.tensor(w),flag)
    return common,a,b,broad


def features(raw,w,inputs,lex,prior):
    recent,copy,present = inputs
    np.testing.assert_array_equal(recent[:,-32:],copy[:,-32:])
    np.testing.assert_array_equal(recent[:,:-81],copy[:,:-81])
    z = np.where(present,lex[copy[:,CENTER]],0)
    assert (z[present]>0).all() and np.array_equal(lex[z],z)
    x = []
    for i in range(0,len(w),128):
        sl = slice(i,i+128)
        common,a,b,_ = distributions(raw[:,sl],w[sl],torch.tensor(lex>0))
        np.testing.assert_allclose(common.numpy(),prior[sl],atol=1.e-10)
        x.append(extract(a,b,z[sl],recent[sl],lex))
    return torch.cat((torch.from_numpy(prior),torch.cat(x)),1),z


def endpoints(raw,w,y,z,lex):
    logs = []
    flag = torch.tensor(lex>0)
    for i in range(0,len(w),128):
        sl = slice(i,i+128)
        _,a,b,c = distributions(raw[:,sl],w[sl],flag)
        ids = torch.as_tensor(y[sl].astype('i8'))
        ix = torch.arange(len(ids))
        assert flag[ids].all()
        mass = a[:,flag].sum(1)
        pick = ids==torch.tensor(z[sl])
        logs.append(torch.stack((a[ix,ids],c[ix,ids],pick*mass),1))
    return torch.cat(logs)


def select(x,arm):
    assert arm in MODES
    return x if arm in RICH else x[:,:16].contiguous()


def learn(arm,x,z,p,steps):
    x = select(x,arm)
    mean,sd = standard(x)
    data = (x-mean)/sd
    g = initial(x.size(1))
    active = torch.from_numpy(z>0).double()
    with torch.no_grad():
        torch.testing.assert_close(g(data),initial(16)(data[:,:16].contiguous()),rtol=0,atol=1.e-12)
    opt = torch.optim.AdamW(g.parameters(),lr=.01,weight_decay=.01)
    history = []
    candidate = p[:,2 if arm in POINT else 1]
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        u = .9*g(data)[:,0].sigmoid()*active
        cost = -((1-u)*p[:,0]+u*candidate).log().view(3,-1).mean(1)
        loss = torch.dot(cost,x.new_tensor([.1,.45,.45]))
        loss.backward()
        opt.step()
        history.append(torch.cat((cost.detach(),loss.detach()[None])))
    trace = torch.stack(history).numpy()
    assert np.isfinite(trace).all() and trace[-1,-1]<trace[0,-1]
    return (g.requires_grad_(False),mean,sd),trace


def nominate(a,flag,z):
    candidate = a.clone()
    candidate[:,flag] = 0.
    mask = z>0
    candidate[mask,z[mask]] = a[mask][:,flag].sum(1)
    candidate[~mask] = a[~mask]
    return candidate


def blend(a,c,flag,u):
    assert u.min()>=0 and u.max()<=.9
    p = torch.where(flag,(1.-u[:,None])*a+u[:,None]*c,a)
    assert (p.sum(1)-1).abs().max()<1.e-11
    assert (p>=a*(.1-1.e-12)).all()
    return p


def forecast(raw,w,y,x,z,models,lex,paired):
    flag = torch.as_tensor(lex>0)
    result = dict(features=x.numpy(),choice=z)
    permission = {}
    for arm,(g,mean,sd) in models.items():
        pred = (.9*g((select(x,arm)-mean)/sd)[:,0].sigmoid()).numpy()
        permission[arm] = np.where(z>0,pred,0.)
        permission[arm+'Shift'] = np.where(z>0,np.roll(pred,len(z)//2),0.)
    outcomes = []
    for i in range(0,len(x),128):
        sl = slice(i,i+128)
        _,a,_,c = distributions(raw[:,sl],w[sl],flag)
        ids = torch.tensor(z[sl].astype('i8'))
        single = nominate(a,flag,ids)
        t = torch.tensor(y[sl].astype('i8'))
        foil = t.reshape(-1,2).flip(1).flatten() if paired else t
        rows = []
        for code,u in permission.items():
            q = single if code.removesuffix('Shift') in POINT else c
            p = blend(a,q,flag,torch.from_numpy(u[sl]))
            truth = p.gather(1,t[:,None])[:,0]
            ahead = truth>p.gather(1,foil[:,None])[:,0]
            rows.append(torch.stack((-truth.log2(),order(p,t),ahead),1))
        outcomes.append(torch.stack(rows).numpy())
    result.update(zip(permission,np.concatenate(outcomes,1),strict=True))
    result.update({'permit'+k:v for k,v in permission.items()})
    return result


def controls():
    a = torch.tensor([[.1,.7,.2],[.9,.05,.05]],dtype=torch.double)
    z = torch.tensor([2,0])
    flag = torch.tensor([False,True,True])
    vote = nominate(a,flag,z)
    torch.testing.assert_close(vote,torch.tensor([[.1,0.,.9],[.9,.05,.05]],dtype=torch.double))
    for value in [0.,.1,.9]:
        p = blend(a,vote,flag,a.new_tensor([value,0.]))
        assert torch.equal(p[1],a[1]) and p[0,0]==.1
        assert abs(p[0,2]-(.2+.7*value))<1.e-15
