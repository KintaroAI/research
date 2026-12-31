"""F534. A single model intervention, followed by literal next-ID scoring."""
import numpy as np
import torch
from recsa_transferage import intervention
from recsa_deliver import forward


def actions(n,cue=None,picks=None):
    q = np.full(n,16382)
    selected = dict(Age4=np.column_stack((q*0,q-128,q*0-1)))
    if cue is not None:
        selected.update(TrueGroup=intervention(q,cue,'Scan'),Wrong=intervention(q,cue^64,'Scan'))
        assert np.all(selected['TrueGroup'][:,2]>=0) and np.all(selected['Wrong'][:,2]>=0)
    if picks is not None:
        for name,pos in picks.items():
            selected[name] = intervention(q,pos,'Scan')
    return selected


def picked(views,rankings,labels):
    return {k:views['pos'][rankings[k+'_rank'][:,0]] for k in labels}


@torch.no_grad()
def predict(model,ids,choices):
    lookup,rows,out = {},[],{}
    for name,slots in choices.items():
        ids_now = []
        for i,(src,dst,parent) in enumerate(slots):
            tag = (i,src,dst,parent) if parent>=0 else (i,0,dst,-1)
            if tag not in lookup:
                lookup[tag] = len(rows)
                rows.append(tag)
            ids_now.append(lookup[tag])
        out[name+'_idx'] = np.array(ids_now)
        out[name+'_address'] = slots
    n = len(rows)
    print('live forecasts',n,'logical',len(ids)*len(choices),flush=True)
    while len(rows)%4:
        rows.append(rows[-1])
    tokens = torch.as_tensor(ids.astype('i8'),device='cuda')
    q = torch.full((4,),16382,device='cuda',dtype=torch.long)
    parts = []
    for block in torch.as_tensor(np.array(rows),device='cuda').split(4):
        logits,_ = forward(model,tokens[block[:,0]],q,block[:,1:])
        parts.append(logits.float().cpu().numpy())
        if len(parts)%256==0:
            print('evaluated',4*len(parts),'forecasts',flush=True)
    out['logits'] = np.concatenate(parts)[:n].copy()
    assert np.isfinite(out['logits']).all()
    return out


def costs(raw,target):
    # The true next IDs first enter here, after forecasts are fixed.
    logits = raw['logits']
    mx = logits.max(1)
    denom = np.log(np.exp(logits.astype(float)-mx[:,None]).sum(1))+mx
    top = np.argmax(logits,axis=1)
    result = {}
    for k,idx in raw.items():
        if k.endswith('_idx'):
            bits = (denom[idx]-logits[idx,target])/np.log(2.)
            assert np.isfinite(bits).all() and bits.min()>=0
            result[k[:-4]] = dict(bits=bits,first=top[idx]==target)
    return result


def qualify(cost):
    rows = {}
    for label in ('Age4','Wrong'):
        gain = cost[label]['bits']-cost['TrueGroup']['bits']
        rows[label] = [float(gain.mean()),*gain.reshape(3,-1).mean(1).tolist()]
    return rows,all(v[0]>=.10 and min(v[1:])>0 for v in rows.values())
