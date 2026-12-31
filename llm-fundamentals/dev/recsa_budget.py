"""F462. Bound extra log loss per word and measure full-vocabulary choices."""
import numpy as np
import torch
import recsa_types as ordinary

BITS = (.01,.04,.10,.25,.5,1.,2.)
ARMS = ('Recent','Copy','Relative','Typed')+tuple('B'+str(int(b*100)) for b in BITS)


def order(p,y):
    """Vocabulary position is the deterministic tie-breaker."""
    truth = p.gather(1,y[:,None])
    first = torch.arange(p.size(1),device=p.device)[None,:]<y[:,None]
    return 1+((p>truth) | ((p==truth)&first)).sum(1)


def mixtures(a,b,w,flag):
    yield a
    yield b
    yield (1-w)*a+w*b
    altered = a.clone()
    altered[:,flag] = (b[:,flag]/b[:,flag].sum(1,keepdim=True))*a[:,flag].sum(1,keepdim=True)
    for limit in (None,*BITS):
        weight = w if limit is None else w.clamp_max(-np.expm1(-np.log(2)*limit))
        update = torch.where(flag,(1-weight)*a+weight*altered,a)
        if limit is not None:
            assert (update>=a*(2.**(-limit)-1.e-13)).all()
        assert torch.equal(update[:,~flag],a[:,~flag])
        assert (update.sum(1)-1.).abs().max()<1.e-10
        yield update


def analyze(z,y,w,flag,paired):
    a,b = [item.double().softmax(1) for item in z]
    target = torch.as_tensor(y,dtype=torch.long,device=a.device)
    weight = torch.as_tensor(w,dtype=torch.double,device=a.device)[:,None]
    alt = target.reshape(-1,2).flip(1).reshape(-1) if paired else target
    values = []
    for p in mixtures(a,b,weight,flag):
        correct = p.gather(1,target[:,None])[:,0]
        wrong = p.gather(1,alt[:,None])[:,0]
        values.append(torch.stack((-correct.log2(),order(p,target),correct>wrong),1))
    out = torch.stack(values,0).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def read(reader,old,archive,label,flag):
    ids = [old[label+'_'+arm+'_ids'].reshape(-1,1024) for arm in ARMS[:2]]
    z = torch.stack([ordinary.read(reader,v) for v in ids])
    y = old['tgt'].flatten()
    weight = old[label+'_Relative_weight'].repeat(2)
    assert flag[y].all() and len(y)==768
    for i in range(2):
        x = z[i]
        # Original FP64 reduction was performed per forward pass.
        target = torch.as_tensor(old['tgt'].repeat(2,axis=0),device='cuda')
        truth = torch.cat([u.double().log_softmax(-1).gather(1,index)/np.log(2)
                           for u,index in zip(x.split(4),target.split(4),strict=True)])
        np.testing.assert_array_equal(truth.cpu().numpy().reshape(-1,2,2),old[label+'_'+ARMS[i]])
    for i,name in enumerate(('mass','other')):
        mass = z[i].double().softmax(1)[:,flag].sum(1)
        np.testing.assert_allclose(mass.cpu().numpy(),archive[label+'_'+name].flatten(),atol=1e-12)
    return z,y,weight


def history(data,flag):
    rows = []
    for i,values in enumerate(data['raw']):
        z = torch.as_tensor(values,device='cuda').view(torch.bfloat16)
        scores = analyze(z,data['target'][i],data['w'][i],flag,False)
        np.testing.assert_allclose(scores[:4,:,0],data['loss'][i,:,:4].T,atol=1.e-10)
        np.testing.assert_array_equal(scores[:4,:,1]==1,data['top'][i,:,:4].T==data['target'][i])
        rows.append(scores)
    return np.stack(rows,1)


def moments(x):
    trial = np.random.default_rng(4621).integers(384,size=(5000,384))
    return [float(x.mean()),*np.quantile(x[trial].mean(1),[.025,.975]).tolist()]


def question(values):
    report = {}
    ref = values[0].reshape(384,2,3)
    for key,v in zip(ARMS,values,strict=True):
        data = v.reshape(384,2,3)
        cost = data[:,:,0]
        rank = data[:,:,1]
        delta = ((rank==1).astype(int)-(ref[:,:,1]==1)).sum(1)
        report[key] = dict(strict=int(data[:,:,2].all(1).sum()),bits=float(cost.mean()),
                           chance=float(2**-cost.mean()),one=int((rank==1).sum()),
                           ten=int((rank<=10).sum()),worst=float((cost-ref[:,:,0]).max()),
                           gain=moments((ref[:,:,0]-cost).mean(1)),
                           extra=[384*x for x in moments(delta)])
    return report


def running(values,names):
    trial = np.random.default_rng(4591).integers(120,size=(5000,120))
    def estimate(x,m):
        y = (x*m).sum(1)[trial].sum(1)/m.sum(1)[trial].sum(1)
        return [float(x[m].mean()),*np.quantile(y,[.025,.975]).tolist()]
    report = {}
    for key,v in zip(ARMS,values,strict=True):
        delta = v[:,:,0]-values[0,:,:,0]
        report[key] = dict(overall=estimate(delta,np.ones_like(names)),names=estimate(delta,names),
                           maximum=float(delta.max()),one=int((v[:,:,1]==1).sum()))
    return report
