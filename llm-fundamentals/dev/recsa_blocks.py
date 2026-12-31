"""F480. Fixed local causal blocks and chronological tree layers in one reader."""
import torch
from torch.nn import functional as F

from subword_model import Reader
from recsa_core import build, qkv, update, rotate
from recsa_walk import fused
from recsa_grad import apply

C = 128
ORDERS = {'LocalFirstLong':'LLTT','TreeFirstLong':'TTLL','LocalLong':'LLLL'}


def block_attention(q,k,v,rot,c=C):
    """Exact causality within the previous and current blocks. Never pad the history."""
    b,h,n,d = q.shape
    assert n>0 and n%c==0
    co,si = rot[:,:n]
    q = rotate(q,co,si).to(v.dtype)
    k = rotate(k,co,si).to(v.dtype)
    first = F.scaled_dot_product_attention(q[:,:,:c],k[:,:,:c],v[:,:,:c],is_causal=True)
    if n==c:
        return first

    def pairs(x):
        chunks = x.reshape(b,h,n//c,c,d)
        z = torch.cat((chunks[:,:,:-1],chunks[:,:,1:]),dim=3)
        return z.reshape(b*h*(n//c-1),1,2*c,d)
    both = F.scaled_dot_product_attention(pairs(q),pairs(k),pairs(v),is_causal=True)
    latter = both[:,:,c:].reshape(b,h,n-c,d)
    return torch.cat((first,latter),dim=2)


class Split(Reader):
    """Exact F435 parameter names and weights. Frozen pools stay outside the optimizer."""
    def __init__(self,base,pools,order):
        super().__init__()
        assert len(order)==len(self.layers)==len(pools) and set(order)<={'L','T'}
        self.load_state_dict(base.state_dict())
        self.order = order
        self.fixed = tuple(pools)
        self.eval().requires_grad_(False).to(base.table.weight.device)

    def hidden(self,states):
        for layer,pool,kind in zip(self.layers,self.fixed,self.order,strict=True):
            q,k,v = qkv(layer,states)
            if kind=='L':
                h = block_attention(q,k,v,self.rot)
            elif torch.is_grad_enabled():
                ks,vs,_ = build(k,v,pool,8,8)
                h,_ = apply(q,ks,vs,self.rot)
            else:
                h,_ = fused(q,k,v,self.rot,pool)
            states = update(layer,states,h)
        return self.norm(states)


def outside(q,cue):
    return q//C-cue//C>4


def decisions(candidate,tree,dense,local,paired,far):
    gain = tree['long']-candidate['long']
    kept = all(10*candidate[k]>=9*tree[k] for k in ('all','Lead4096','Lead16384'))
    stable = candidate['short']-tree['short']<=.03
    utility = gain>=.03 and kept and stable
    close = utility and candidate['long']-dense['long']<=.02
    evidence = (candidate['all']-local['all']>=10 and far>=5 and
                candidate['long']-local['long']<=.03)
    def judge(point,bound):
        return 'negative' if not point else ('success' if bound>0 else 'inconclusive')
    lo = paired['Tree']['long'][1]
    return dict(quality=judge(utility,lo),dense=judge(close,lo),
                reach=judge(evidence,paired['Local']['all'][1]))
