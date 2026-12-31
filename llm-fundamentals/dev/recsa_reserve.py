"""F504. Change reservation policy at fixed width, retaining F499's softmax."""
import math
import numpy as np
import torch
import recsa_core as core
from recsa_variant import won

RULES = dict(Search8=(8,1),Near4=(8,4),Early4=(8,-4),Recent8=(8,8),
             Search16=(16,1),WideNear8=(16,8))


def candidates(keys,q,times,name):
    width,priority = RULES[name]
    b,h,n,d = q.shape
    depth = len(keys)-1
    slot = torch.arange(keys[-1].size(-2),device=q.device)
    ids = slot.expand(b,h,n,-1)
    valid = ids<=times[:,None]//(8**depth)
    for level in range(depth,-1,-1):
        score = (q.unsqueeze(-2)*core.gather(keys[level],ids)).sum(-1)*d**-.5
        if not level:
            yield level,ids,score,valid,valid
            return
        slot = torch.arange(ids.size(-1),device=q.device)
        current = ids==times[:,None]//(8**level)
        if priority<0:
            force = current | (slot < -priority-1)
        else:
            force = slot>=valid.sum(-1,keepdim=True)-priority
        rank = score.masked_fill(force,torch.inf).masked_fill(~valid,-torch.inf)
        pick = rank.topk(min(width,len(slot)),sorted=False).indices.sort(-1).values
        yield level,ids,score,valid,valid.scatter(-1,pick,False)
        ix = (ids.gather(-1,pick).unsqueeze(-1)*8+torch.arange(8,device=q.device)).flatten(-2)
        valid = valid.gather(-1,pick).repeat_interleave(8,-1)&(ix<=times[:,None]//8**(level-1))
        ids = ix.clamp_max(keys[level-1].size(-2)-1)


def read(q,k,v,rot,name,record=False,positions=None,check=False):
    q,k = (core.rotate(a,*rot[:,:a.size(-2)]) for a in (q,k))
    keys,values,_ = core.build(k,v,None,8,8)
    states,work,leaves = [],[],[]
    for t in torch.arange(q.size(-2),device=q.device).split(256):
        scores,nodes,stats = [],[],[]
        for level,ix,z,valid,kept in candidates(keys,q.index_select(-2,t),t,name):
            nodes.append((level,ix))
            scores.append((z+level*math.log(8)).masked_fill(~kept,-torch.inf))
            if record:
                stats.append(torch.stack((valid.sum(-1),kept.sum(-1)),-1))
            if positions is not None and level==0:
                leaves.append(ix.masked_fill(~kept,-1).to(torch.int16))
        if record:
            w = torch.stack(stats,-2)
            assert torch.equal(w,w[:1,:1].expand_as(w))
            work.append(w[0,0])
        allscores = torch.cat(scores,-1)
        if check:
            seen = allscores.isfinite()
            first = torch.cat([ix*8**lvl for lvl,ix in nodes],-1)
            length = torch.cat([torch.full_like(ix,8**lvl) for lvl,ix in nodes],-1)*seen
            ordered,index = first.masked_fill(~seen,q.size(-2)).sort(-1)
            length = length.gather(-1,index)
            assert (length.sum(-1)==t+1).all()
            assert (ordered[length>0]==(length.cumsum(-1)-length)[length>0]).all()
        weights = allscores.softmax(-1)
        y = 0.
        for (lvl,ix),a in zip(nodes,weights.split([z.size(-1) for z in scores],-1),strict=True):
            y = y+(a.unsqueeze(-1)*core.gather(values[lvl],ix)).sum(-2)
        states.append(y)
    heads = None
    if positions is not None:
        heads = torch.cat(leaves,2)[torch.arange(len(q),device=q.device),:,positions]
    return torch.cat(states,-2),torch.cat(work) if work else None,heads


def forward(model,ids,name,positions=None,record=False,check=False):
    x = model.table(ids)
    work,leaves = [],[]
    for layer in model.layers:
        y,w,leaf = read(*core.qkv(layer,x),model.rot,name,record,positions,check)
        if record:
            work.append(w)
        if positions is not None:
            leaves.append(leaf)
        x = core.update(layer,x,y)
    h = model.norm(x)
    if positions is not None:
        h = h[torch.arange(len(ids),device=ids.device),positions]
    return (model.read(h),torch.stack(work).cpu().numpy().astype('i2') if work else None,
            torch.stack(leaves,1) if leaves else None)


def paired(x):
    draws = np.random.default_rng(5041).integers(len(x),size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(x[draws].mean(1),[.025,.975]).tolist()]


def decide(row,total,controls=()):
    if row['same']*10<total*9:
        return 'negative'
    if not controls:
        if row['extra'][0]>=.02 or row['error'][0]>=.005:
            return 'negative'
        ok = row['extra'][2]<.02 and row['error'][2]<.005
    else:
        if min(row['saving'][k][0] for k in controls)<.01:
            return 'negative'
        ok = min(row['saving'][k][1] for k in controls)>0
    return 'success' if ok else 'inconclusive'


def metrics(a):
    rows,verdict = {},{}
    full = won(a['Full_scores'])
    for name in RULES:
        win = won(a[name+'_scores'])
        bits = a[name+'_bits']
        chosen = a[name+'_choice']==a['target']
        err = (a['Full_choice']==a['target'])*1.-chosen
        opened = (a[name+'_leaves']==a['cue'][:,None,None,None,None]).any((2,3,4)).all(1)
        r = dict(bits=float(bits.mean()),correct=int(chosen.sum()),both=int(opened.sum()),
                 first=int((a[name+'_first']==a['tgt']).sum()),pairs=int(win.sum()),
                 same=int((win&full).sum()),change=paired((win*1.-full)*len(win)),
                 extra=paired((bits-a['Full_bits']).mean(1)),error=paired(err.mean(1)),
                 saving={k:paired((a[k+'_bits']-bits).mean(1)) for k in RULES
                         if RULES[k][0]==RULES[name][0] and k!=name})
        rows[name] = r
        verdict[name] = decide(r,int(full.sum()))
    return dict(results=rows,replacement=verdict,
                primary=decide(rows['Near4'],int(full.sum()),['Search8','Early4']),
                wide=decide(rows['WideNear8'],int(full.sum()),['Search16']))
