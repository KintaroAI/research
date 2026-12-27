"""F103. Sample from a sliding context or reveal one real character after each forecast."""
import numpy as np
import torch

import verse_model as v
from verse_growth import Gate


def order(nets,context,gate):
    # Reset position zero on the short window as in training. The last char is
    # observed. Its successor is not available to any model or to the table.
    prefix = context[:,-33:]
    costs = torch.stack([v.errors(net,prefix).mean(1) for net in nets],1)
    if gate is not None:
        costs.masked_fill_(~gate(prefix),torch.inf)
    return costs, costs.argsort(dim=1,stable=True)


def selected(prob,rank,mix):
    picked = prob[torch.arange(len(prob),device=prob.device),rank[:,0]]
    if mix:
        second = prob[torch.arange(len(prob),device=prob.device),rank[:,1]]
        return (picked+second)*.5
    return picked


@torch.no_grad()
def produce(nets,context,uniform,interval,gate=None,mix=False,forced=None,actual=None):
    """Full audit. All writers forecast. Only the chosen distribution may emit."""
    n,t = uniform.shape
    device = context.device
    costs = torch.full((n,t,len(nets)),torch.inf,device=device)
    primary = torch.zeros((n,t),dtype=torch.long,device=device)
    secondary = primary.clone()
    out = torch.empty_like(primary)
    probs = torch.empty((n,t,v.V),device=device)
    temperature = .8 if actual is None else 1.
    for k in range(t):
        if forced is not None:
            rank = forced[:,k:k+1]
        elif len(nets)==1:
            rank = primary[:,k:k+1]
        elif k==0 or (interval and k%interval==0):
            costs[:,k],rank = order(nets,context,gate)
        primary[:,k] = rank[:,0]
        if mix:
            secondary[:,k] = rank[:,1]
        p = torch.stack([torch.softmax(net(context)[:,-1]/temperature,-1) for net in nets],1)
        probs[:,k] = selected(p,rank,mix)
        if actual is None:
            cdf = probs[:,k].double().cumsum(-1)
            cdf /= cdf[:,-1:].clone()
            out[:,k] = (cdf<uniform[:,k:k+1]).sum(1)
        else:
            out[:,k] = actual[:,k]
        context = torch.cat([context[:,1:],out[:,k:k+1]],1)
    result = dict(ids=out,routes=primary,probs=probs,cost=costs)
    if mix:
        result['secondary'] = secondary
    return {k:arr.cpu().numpy() for k,arr in result.items()}


def run(out):
    torch.cuda.set_device(1)
    with np.load(out/'data.npz') as f:
        symbols = f['alphabet']

    def decode(ids):
        return [bytes(symbols[row]).decode('ascii') for row in ids]

    rng = np.random.default_rng(2934)
    uniform = rng.random((100,128))
    shuffle = np.arange(100)
    while (shuffle==np.arange(100)).any():
        shuffle = rng.permutation(100)
    np.savez(out/'draws.npz',uniform=uniform,shuffle=shuffle)
    uniform = torch.as_tensor(uniform,device='cuda')
    rows = v.get_data(out,'cuda')['writing']
    context,truth = rows[:,:128],rows[:,128:]
    writing = dict(prompts=decode(context.cpu().numpy()),real=decode(truth.cpu().numpy()),arms={})
    gate = Gate.load(out,'cuda')

    def group(name):
        return [net.eval().requires_grad_(False) for net,_ in v.load(out/(name+'.pt'),'cuda')]

    def check(name,nets,interval=0,table=None,mix=False,permuted=None):
        schedules = []
        for k,actual in enumerate((None,truth)):
            forced = None if permuted is None else torch.as_tensor(permuted[k][shuffle],device='cuda')
            res = produce(nets,context,uniform,interval,table,mix,forced,actual)
            label = 'generated' if k==0 else 'real'
            np.savez_compressed(out/f'{name}-{label}.npz',**res)
            schedules.append(res['routes'])
            if k==0:
                entry = dict(interval=interval,text=decode(res['ids']),routes=res['routes'].tolist())
                if mix:
                    entry['secondary'] = res['secondary'].tolist()
            else:
                p = np.take_along_axis(res['probs'],res['ids'][...,None],2)
                bpc = -np.log2(p.astype(float)).mean()
                entry.update(rolling_bpc=bpc,real_changes=int((np.diff(res['routes'])!=0).sum()))
        writing['arms'][name] = entry
        print(name,'real',round(bpc,5),'changed',int((np.diff(schedules[0])!=0).sum()),flush=True)
        return schedules

    for d in v.WIDTHS:
        tag = 'init' if d in (48,136) else 'solo'
        check(tag+str(d),group(f'base{d}-5000'))
    for d in (48,136):
        check(f'solo{d}',group(f'solo{d}-10000'))
    for system in ('pair','flat','tree'):
        nets = group(system+'-10000')
        table = gate if system=='tree' else None
        for policy,interval in [('fixed',0),('16',16),('mix',1),('1',1)]:
            schedules = check(system+'.'+policy,nets,interval,table,policy=='mix')
        if system=='tree':
            check('tree.shuffle',nets,1,permuted=schedules)
        if system!='flat':
            for j,net in enumerate(nets):
                check(f'{system}.leaf{j}',[net])
    v.dump(out/'writing.json',writing)
