"""F494. Send one estimated location to an unmodified reader on each query."""
import numpy as np
import torch

from recsa_relay import link,route
from recsa_transfer import dist

PAIRED = ('Free','Relay','Displaced','Nearby','Sender')
PLAIN = ('Free','Relay','Nearby')


def recommendations(senders,pools,ids,q,edited):
    entries = {}
    for name in ('Relay','Displaced') if edited else ('Relay',):
        items = link.proposal(senders[name],pools,ids,q)
        entries.update({name+k:v for k,v in items.items()})
    addr = entries['Relaywhere']
    entries['Nearbywhere'] = torch.where((addr^32)<=q,addr^32,addr)
    return entries


def decide(reader,senders,ids,q,edited,inspect):
    model,pools = reader
    choices = recommendations(senders,pools,ids,q,edited)
    if inspect:
        changed = torch.arange(ids.size(1),device='cuda')>q[:,None]
        broken = torch.where(changed,(ids+691)%10000,ids)
        check = recommendations(senders,pools,broken,q,edited)
        assert all(torch.equal(v,check[k]) for k,v in choices.items())
    result = {}
    for key in PAIRED if edited else PLAIN:
        if key=='Sender':
            states = link.kernel.hidden(senders['Relay'],ids,pools)
            result[key] = senders['Relay'].read(states[torch.arange(len(q),device=q.device),q])
            continue
        kind = 'Score' if key=='Free' else 'Exact'
        pos = q if key=='Free' else choices[key+'where']
        z,(parents,_,coverage,work) = route.intervention(model,ids,pools,q,pos,kind)
        if inspect:
            shadow,_ = route.intervention(model,broken,pools,q,pos,kind)
            assert torch.equal(z,shadow)
        result[key] = z
        choices[key+'work'] = work
        choices[key+'coverage'] = coverage
        choices[key+'parents'] = parents
    return choices,result


@torch.no_grad()
def price(reader,senders,ids,q,tgt,edited,check=False):
    n = len(ids)
    step = 4 if edited else 16
    assert ids.shape==(n,4096) and q.shape==(n,) and n%step==0
    assert tgt.shape==(n,2 if edited else 1)
    rot = link.bench.rotations(4096,'cuda')
    for model in (reader[0],*senders.values()):
        model.rot = rot
    history,query,labels = [torch.as_tensor(x,dtype=torch.long,device='cuda') for x in (ids,q,tgt)]
    batches = []
    for i in range(0,n,step):
        sl = slice(i,i+step)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            trace,answers = decide(reader,senders,history[sl],query[sl],edited,check and i==0)
        for k,z in answers.items():
            trace[k+'scores'] = z.double().log_softmax(-1).gather(-1,labels[sl])/np.log(2)
            trace[k+'first'] = z.argmax(-1)
        batches.append(trace)
    raw = {k:torch.cat([r[k] for r in batches]).cpu().numpy() for k in batches[0]}
    raw.update(q=q,tgt=tgt)
    assert all(np.isfinite(v).all() for v in raw.values())
    for key in (PAIRED[:-1] if edited else PLAIN):
        np.testing.assert_array_equal(raw[key+'work'],raw['Freework'])
        assert (raw[key+'coverage']==q[:,None,None]+1).all()
        if key!='Free':
            assert (raw[key+'parents']==raw[key+'where'][:,None,None,None]//8).any(-1).all()
    if edited:
        return {k:v.reshape(n//2,2,*v.shape[1:]) for k,v in raw.items()}
    return raw


def placements(reader,senders,x,q,cue,tgt,check=False):
    data = price(reader,senders,x.reshape(-1,4096),q.repeat(2),tgt.repeat(2,0),True,check)
    data.update(cue=cue,q=q,tgt=tgt)
    return data


def plain(reader,senders,words,subset,check=False):
    seq = np.asarray(words[-4097:],dtype='i8')
    positions = np.arange(4064,4096)
    x = np.broadcast_to(seq[:-1],(32,4096)).copy()
    data = price(reader,senders,x,positions,seq[positions+1,None],False,check)
    data['eligible'] = subset[data['tgt'][:,0]]
    return data


def draws(n):
    return np.random.default_rng(4941).integers(n,size=(5000,n))


def paired(delta):
    return [int(delta.sum()),*np.percentile(delta[draws(len(delta))].sum(1),[2.5,97.5]).tolist()]


def report(raw):
    table,wins = {},{}
    for k in PAIRED:
        z = raw[k+'scores']
        wins[k] = dist.ev.wins(dict(scores=z))
        first = int((raw[k+'first']==raw['tgt']).sum())
        table[k] = dict(pairs=int(wins[k].sum()),first=first)
        if k in ('Relay','Nearby','Displaced'):
            ok = raw[k+'where']//8==raw['cue'][:,None]//8
            table[k].update(right=int(ok.sum()),both=int(ok.all(1).sum()))
    table['gains'] = {key:paired(wins['Relay']-wins[key]) for key in ('Free','Nearby','Displaced')}
    return table,wins['Relay']-wins['Sender']


def conditional(delta,mask):
    amount = (delta*mask).sum(1)
    support = mask.sum(1)
    sample = draws(len(amount))
    assert (support[sample].sum(1)>0).all()
    averages = amount[sample].sum(1)/support[sample].sum(1)
    return [float(amount.sum()/support.sum()),*np.quantile(averages,[.025,.975]).tolist()]


def ordinary(raw):
    valid = raw['eligible']
    assert valid.shape==(120,32) and valid.sum()>=100
    out = dict(eligible=int(valid.sum()))
    for k in PLAIN:
        cost = -raw[k+'scores'][...,0]
        delta = cost+raw['Freescores'][...,0]
        out[k] = dict(bits=float(cost.mean()),overall=conditional(delta,np.ones_like(valid)),
                      names=conditional(delta,valid),harmed=int((delta>0).sum()),worst=float(delta.max()),
                      changed=int((raw[k+'first']!=raw['Freefirst']).sum()),
                      correct=int((raw[k+'first']==raw['tgt'][...,0]).sum()))
    return out


def verdict(lead,gap,combined,prices):
    gains = list(gap['gains'].values())
    transfer = (gap['Relay']['both']>=96 and gap['Relay']['pairs']>=75 and
                min(v[0] for v in gains)>=30 and lead['Relay']['pairs']*10>=9*lead['Free']['pairs'])
    def gate(point,test):
        return 'negative' if not point else 'success' if test else 'inconclusive'
    def safe(i):
        return prices['Relay']['overall'][i]<.002 and prices['Relay']['names'][i]<.05
    bounds = min(v[1] for v in gains)>0
    return dict(recall=gate(transfer,bounds),safety=gate(safe(0),safe(2)),
                joint=gate(transfer and safe(0),bounds and safe(2)),
                sender=gate(combined[0]>0,combined[1]>0))
