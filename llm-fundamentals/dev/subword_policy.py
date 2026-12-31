"""F496. Apply the F178 policy to projected subword keys, or to a complete reader."""
import numpy as np
import torch
from torch.nn import functional as F

import attention_replay as cpu
import search_tree as tree
from recsa_core import qkv,rotate,update

METHODS = ('Local','Recent','Mean','Tree','Time8')
ALL = ('Full',*METHODS)
AT = np.arange(63,4096,64)
FIELDS = ('error2','norm2','tv','local_reads','exact_reads','summaries','probes')


def refine(route,levels):
    slots = torch.arange(8,device=route.winners.device)
    parts = [(levels[level.size//8],(idx[...,None]*8+slots).flatten(-2).clamp_min(-1))
             for level,idx in route.rejected]
    return tree.Route(route.winners,parts,route.visits)


def attention(q,k,v,name,positions=None):
    """Single sequence. Dot products always use dense post-rotation coordinates."""
    assert name in ALL and q.size(0)==1 and q.shape==k.shape==v.shape
    if name=='Full':
        exact = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return exact if positions is None else exact[:,:,positions]
    q,k,v = (t[0] for t in (q,k,v))
    keys = {} if name=='Local' else {t.size:t for t in tree.build(k,v,4 if name=='Time8' else 32)}
    levels = [t for size,t in keys.items() if size>=32]
    if positions is None:
        positions = torch.arange(q.size(1),device=q.device)
    out = []
    for pos in positions.split(256):
        query = q[:,pos]
        if name=='Local':
            kept = pos.new_empty((q.size(0),len(pos),0))
            plan = tree.Route(kept,[],None)
        else:
            method = 'Recent' if name=='Recent' else 'Mean'
            plan = tree.descend(query,levels,tree.local_start(pos),method)
            if name=='Time8':
                plan = refine(plan,keys)
        out.append(tree.read(query,k,v,pos,plan,summaries=name not in ('Mean','Local')))
    return torch.cat(out,dim=1)[None]


def forward(model,ids,method,record=False):
    assert ids.shape==(1,4096)
    state = model.table(ids)
    inputs,outputs = [],[]
    for layer in model.layers:
        q,k,v = qkv(layer,state)
        q,k = (rotate(t,*model.rot) for t in (q,k))
        y = attention(q,k,v,method)
        if record:
            inputs.append(torch.stack([q,k,v],dim=-2)[0].cpu().numpy())
            outputs.append(y[0].cpu().numpy())
        state = update(layer,state,y)
    z = model.read(model.norm(state))[0]
    if record:
        return z,dict(text=ids[0].cpu().numpy(),qkv=np.stack(inputs),outputs=np.stack(outputs))
    return z


def price(z,labels):
    cost = F.cross_entropy(z,labels,reduction='none').cpu().numpy().astype('f8')/np.log(2)
    top = z.argmax(1).cpu().numpy()
    assert np.isfinite(cost).all() and cost.shape==top.shape==(4096,)
    return dict(bits=cost,choice=top.astype('i2'))


def screen(archive,methods=ALL):
    metrics = np.zeros((len(methods),4,4,len(AT),len(FIELDS)))
    reference = np.zeros((*metrics.shape[:-1],64))
    for i,x in enumerate(archive['qkv']):
        for j,head in enumerate(x):
            for a,(t,row,_) in enumerate(cpu.rows(head,AT,methods)):
                assert t==AT[a]
                for m,method in enumerate(methods):
                    metrics[m,i,j,a] = [row[method][k] for k in FIELDS]
                    reference[m,i,j,a] = row[method]['output']
    return metrics,reference


def alignment(pack,ref):
    positions = torch.tensor(AT,device='cuda')
    observed = []
    for layer in pack['qkv']:
        q,k,v = torch.tensor(layer[None],device='cuda').unbind(-2)
        outputs = torch.stack([attention(q,k,v,m,positions)[0] for m in ALL])
        observed.append(outputs.cpu().numpy())
    actual = np.stack(observed,axis=1)
    np.testing.assert_array_equal(actual[0],pack['outputs'][:,:,AT])
    error = actual-ref
    relative = np.sqrt((error**2).sum((1,2,3,4))/(ref**2).sum((1,2,3,4)))
    maximum = abs(error).max((1,2,3,4))
    print('Maximum and relative operator errors',maximum,relative,flush=True)
    assert maximum[0]<1.e-4 and maximum[1:].max()<.01 and relative[1:].max()<.001
    return actual
