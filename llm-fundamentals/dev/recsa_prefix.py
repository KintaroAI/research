"""F492. Follow the same target positions as histories grow."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from recsa_blocks import ORDERS,Split,qkv,update,block_attention,fused
from recsa_continue import prompt

WIDTH,WINDOWS,TAIL = 65536,28,512
LENGTHS = (1024,4096,16384,65536,131072,262144)
LONG = ('DenseLong','LearnedLong',*ORDERS)
ARMS = (*LONG,'Dense','Learned')
PRIMARY = ('16384','65536')


def ends(n):
    step = max(n//WIDTH,1)
    return WIDTH*(1+step*np.arange(1,1+WINDOWS//step))


def inputs(seq,end,n,donor=False):
    x = seq[end-n:end]
    if donor:
        assert n==WIDTH
        j = end//WIDTH-2
        other = ((j+WINDOWS//2)%WINDOWS+2)*WIDTH
        x = torch.cat((seq[other-n:other-4096],x[-4096:]))
    return x[None],seq[end-TAIL+1:end+1]


def rotated(model,ids,rot,origin,pools=None):
    if pools is not None:
        model.rot = rot[:,:64].contiguous()
        return prompt.kernel.hidden(model,ids,pools)
    """Only absolute-position layers receive a shifted rotary table."""
    state = model.table(ids)
    if isinstance(model,Split):
        for layer,kind,pool in zip(model.layers,model.order,model.fixed,strict=True):
            q,k,v = qkv(layer,state)
            if kind=='L':
                y = block_attention(q,k,v,rot[:,origin:origin+ids.size(1)])
            else:
                y,_ = fused(q,k,v,rot[:,:64].contiguous(),pool)
            state = update(layer,state,y)
        return model.norm(state)
    for layer in model.layers:
        state = layer(state,rot[:,origin:origin+ids.size(1)])
    return model.norm(state)


@torch.no_grad()
def logits(model,pools,ids,rot,origin=0,count=TAIL):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        if origin:
            state = rotated(model,ids,rot,origin,pools)
        else:
            model.rot = rot
            state = model.hidden(model.table(ids)) if pools is None else prompt.kernel.hidden(model,ids,pools)
        return model.read(state[:,-count:])


def forecast(z,target):
    # Match the archived F435 autocast loss including its reduction order.
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=z.is_cuda):
        bits = F.cross_entropy(z[0],target,reduction='none').double().cpu().numpy()/np.log(2)
    return torch.from_numpy(bits),z[0].argmax(-1)


def compute(reader,stream,case):
    n = WIDTH if case=='Swap' else 4096 if case=='Shift' else int(case)
    origin = WIDTH-n if case=='Shift' else 0
    rot = prompt.bench.rotations(n+origin,'cuda')
    rows = []
    for end in ends(n):
        x,target = inputs(stream,int(end),n,case=='Swap')
        z = logits(*reader,x,rot,origin)
        rows.append(forecast(z,target))
    cost,choice = [torch.stack(v).cpu().numpy() for v in zip(*rows)]
    assert cost.shape==choice.shape==(len(ends(n)),TAIL)
    assert np.isfinite(cost).all() and choice.min()>=0 and choice.max()<10000
    return cost,choice.astype('i2')


def interval(a,grouped=False):
    x = a.mean(1)
    if grouped:
        x = x.reshape(2,-1).mean(0)
    draw = np.random.default_rng(4921).integers(len(x),size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(x[draw].mean(1),[.025,.975]).tolist()]


def decide(row):
    def guard(compare):
        data = [row[n][compare] for n in PRIMARY]
        if max(v[0] for v in data)>=.03:
            return 'negative'
        return 'success' if max(v[2] for v in data)<.03 else 'inconclusive'
    a,b = guard('own'),guard('dense4k')
    overall = ('negative' if 'negative' in (a,b) else
               'success' if a==b=='success' else 'inconclusive')
    return dict(stable=a,practical=b,competitive=overall)


def summary(raw):
    results = {}
    for arm in ARMS:
        row = {}
        base = '4096' if arm in LONG else '1024'
        dense = 'DenseLong' if arm in LONG else 'Dense'
        for n in LENGTHS:
            name = str(n)
            k = max(1,n//WIDTH)
            xy = raw[arm+name]
            reset = raw[arm+base][k-1::k]
            row[name] = dict(bits=float(xy.mean()),own=interval(xy-reset),
                             dense4k=interval(xy-raw['DenseLong4096'][k-1::k]),
                             full=interval(raw[dense+name]-xy),blocks=len(xy))
        for method,key in [('Swap','65536'),('Shift','4096')]:
            if method=='Shift' and arm not in LONG:
                continue
            x,y = arm+method,arm+key
            diff = raw[x]-raw[y]
            row[method] = dict(change=interval(diff,method=='Swap'),
                               changed=int((raw[x+'choice']!=raw[y+'choice']).sum()),
                               absolute=float(np.abs(diff).mean()),peak=float(np.abs(diff).max()))
        results[arm] = row
    assert results['LocalLong']['Swap']['changed']==results['LocalLong']['Swap']['peak']==0
    assert results['LearnedLong']['Shift']['changed']==results['LearnedLong']['Shift']['peak']==0
    return results,{arm:decide(results[arm]) for arm in LONG}
