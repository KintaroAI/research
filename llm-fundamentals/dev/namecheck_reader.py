"""F502. Apply the frozen F496 policy independently to all heads of four prompts."""
import numpy as np
import torch

import subword_policy as policy
from recsa_core import qkv, rotate, update


BATCH = 4
ALL = policy.ALL
SCOPES = ('Lead','Gap')


def forward(model,ids,position,method):
    assert ids.shape == (BATCH,4096) and position.shape == (BATCH,)
    state = model.table(ids)
    for layer in model.layers:
        if method == 'Full':
            state = layer(state,model.rot)
            continue
        q,k,v = qkv(layer,state)
        q,k = (rotate(t,*model.rot) for t in (q,k))
        # F496 attention pools along time separately for each head. Never join times.
        separate = [a.reshape(1,BATCH*4,4096,64) for a in (q,k,v)]
        y = policy.attention(*separate,method).reshape(BATCH,4,4096,64)
        state = update(layer,state,y)
    h = model.norm(state)
    return model.read(h[torch.arange(BATCH,device=ids.device),position])


def query(model,text,q,method,reverse=False):
    assert len(text)%2 == 0 and text.shape[1:] == (2,4096)
    n = len(text)*2
    order = np.arange(n)[::-1] if reverse else np.arange(n)
    raw = torch.as_tensor(text.reshape(n,4096)[order].astype('i8'),device='cuda')
    pos = torch.as_tensor(q.repeat(2)[order].astype('i8'),device='cuda')
    batches = [forward(model,x,t,method) for x,t in zip(raw.split(BATCH),pos.split(BATCH),strict=True)]
    z = torch.cat(batches).cpu().numpy()[np.argsort(order)]
    assert np.isfinite(z).all() and z.shape == (n,10000)
    return z.reshape(-1,2,10000)


def fixtures(model,data):
    x = torch.as_tensor(data['LeadText'][:2].reshape(4,4096).astype('i8'),device='cuda')
    t = torch.as_tensor(data['LeadQ'][:2].repeat(2),device='cuda')
    suffix = torch.arange(4096,device='cuda') > t[:,None]
    changed = torch.where(suffix,(x+173)%10000,x)
    sample = {}
    for method in ALL:
        batch = forward(model,x,t,method)
        reference = policy.forward(model,x[:1],method)[t[0]]
        delta = (batch[0]-reference).abs().max().item()
        assert delta < .002 and batch[0].argmax() == reference.argmax(),(method,delta)
        assert torch.equal(batch,forward(model,changed,t,method)),method
        sample[method] = delta
    gap = query(model,data['GapText'][:2],data['GapQ'][:2],'Local')
    np.testing.assert_array_equal(gap[:,0],gap[:,1])
    return sample


def counts():
    pos = np.arange(4096)
    limit = np.maximum(0,(pos//128-1)*128)
    kept, probes, rejected = [np.zeros_like(pos) for _ in range(3)]
    for depth in range(12,4,-1):
        offered = 2*kept+(limit//(1<<depth))%2
        probes += np.where(offered > 4,offered,0)
        kept = np.minimum(offered,4)
        rejected += offered-kept
    result = {}
    for method in ALL:
        full = method == 'Full'
        exact = 32*kept if method not in ('Local','Full') else np.zeros_like(pos)
        summaries = rejected*(8 if method == 'Time8' else int(method in ('Recent','Tree')))
        work = dict(local=pos+1-limit, exact=limit if full else exact,
                    summaries=summaries, probes=probes*int(method in ('Mean','Tree','Time8')))
        result[method] = {key:float(x.mean()) for key,x in work.items()}
        result[method]['reads'] = sum(result[method].values())
    return result
