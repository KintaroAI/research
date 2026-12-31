"""F510. Supply one privileged eight-ID location to the frozen F506 reader."""
import numpy as np
import torch

import recsa_bands as age

GAP = 15360
WIDTH = 16384
ARMS = ('TrueOld','WrongOld','TrueNear','WrongNear')


def places(cue, arm):
    """Both edits get the same absolute coordinates, regardless of the source."""
    assert arm in ARMS
    start = cue//8*8
    origin = start ^ 64 if arm.startswith('Wrong') else start
    return origin, start + (GAP if arm.endswith('Near') else 0)


def attend(q, k, v, rot, pos, cue, arm):
    """q, k are unrotated. Return just the question's attention and eight leaf weights."""
    b,h,n,d = q.shape
    assert n==WIDTH and d==64
    idx = torch.arange(b,device=q.device)
    block,sub = pos//128,pos%128
    # The complete first 64-block subtree contributes its sixteen 512-ID means.
    # Every cue here is in that subtree. Actual layouts are checked at setup.
    parent = cue//512
    _,index,clock,_,flat,mask = age.plan(n,q.device,4)
    query = age.rotate(q[idx,:,pos],*rot[:,pos,None,:])
    keys = age.rotate(k,*rot)
    local = (block[:,None]-4)*128+torch.arange(640,device=q.device)
    def band(x):
        return x[idx[:,None],:,local].transpose(1,2)
    def pooled(x):
        # Avoid materializing summaries for every block of every query.
        return age.roll(x,index[block])[idx,:,idx]
    old = age.rotate(pooled(keys),*clock[:,block,None,:,:])
    prior = flat[block]
    src,dst = places(cue,arm)
    j = torch.arange(8,device=q.device)
    original = src[:,None]+j
    virtual = dst[:,None]+j
    def leaves(x):
        return x[idx[:,None],:,original].transpose(1,2)
    current = age.rotate(leaves(k),*rot[:,virtual].unsqueeze(2))
    prior[idx,parent] = -torch.inf
    key = torch.cat((band(keys),old,current),-2)
    val = torch.cat((band(v),pooled(v),leaves(v)),-2)
    prior = torch.cat((mask[block,sub],prior,q.new_zeros(b,8)),-1)
    scores = (query.unsqueeze(-2)*key).sum(-1)/8 + prior[:,None,:]
    probs = scores.softmax(-1)
    return (probs.unsqueeze(-1)*val).sum(-2),probs[...,-8:]


@torch.no_grad()
def forward(model,x,pos,cue,arm):
    """Apply F506 to all positions except the question, which develops its own state."""
    assert not torch.backends.cuda.matmul.allow_tf32
    rot = age.rotations(x.size(-1),x.device)
    state = model.table(x)
    idx = torch.arange(len(x),device=x.device)
    weights = []
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = age.qkv(layer,state)
        y = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        y[idx,:,pos],a = attend(q,k,v.float(),rot,pos,cue,arm)
        weights.append(a)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state = age.update(layer,state,y.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits = model.read(model.norm(state)[idx,pos])
    return logits,torch.stack(weights,1)


def interval(x):
    sample = np.random.default_rng(5101).integers(len(x),size=(5000,len(x)))
    return [float(x.sum()),*np.quantile(x[sample].sum(1),[.025,.975]).tolist()]


def judge(gain,control,interaction=False):
    if gain[0]<10 or control[0]<(0 if interaction else 10) or interaction and control[0]==0:
        return 'negative'
    return 'success' if min(gain[1],control[1])>0 else 'inconclusive'


def summary(a):
    rows,wins = {},{}
    for arm in ('Age4',*ARMS):
        aa,ab,ba,bb = a[arm+'_scores'].reshape(-1,4).T
        w = wins[arm] = ((aa>ab)&(bb>ba)).astype(int)
        delta = ((aa-ab)+(bb-ba))/2
        first = a[arm+'_first']==a['tgt']
        row = rows[arm] = dict(pairs=int(w.sum()),first=int(first.sum()),
                               positive=int((delta>0).sum()),median=float(np.median(delta)))
        if arm=='Age4':
            continue
        weights = a[arm+'_attention']
        selected = np.take_along_axis(weights,a['cue'][:,None,None,None,None]%8,axis=-1)
        row['peak'] = float(selected.max((2,3,4)).mean())
        row['group'] = float(weights.sum(-1).max((2,3)).mean())
        row['gain'] = interval(w-wins['Age4'])
    decisions = {}
    differences = {}
    for age_name in ('Near','Old'):
        key = 'True'+age_name
        d = differences[age_name] = wins[key]-wins['Wrong'+age_name]
        change = rows[key]['over_wrong'] = interval(d)
        decisions[key] = judge(rows[key]['gain'],change)
    effect = interval(wins['TrueNear']-wins['TrueOld'])
    interaction = interval(differences['Near']-differences['Old'])
    decisions['position'] = judge(effect,interaction,True)
    return dict(results=rows,decision=decisions,effect=effect,interaction=interaction)
