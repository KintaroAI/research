"""Independent autograd along the exact selected addresses from F423."""
import torch
from recsa_bench import rotations
from recsa_grad import core,apply


def oracle(q,keys,values,rot,record):
    # Read only the final normalized mixture and differentiate it with torch.
    outputs = []
    b,h,t,_ = q.shape
    depth = len(keys)-1
    for pos in torch.arange(t,device=q.device).split(128):
        idx = torch.arange(keys[-1].size(-2),device=q.device).expand(b,h,len(pos),-1)
        logs,terms = [],[]
        for i in range(depth,-1,-1):
            allowed = idx<=pos[:,None]//8**i
            count = allowed.sum(-1)-1
            local = core.rotate(q[:,:,pos],rot[0][count],rot[1][count])
            valid = idx.clamp_max(keys[i].size(-2)-1)
            key = core.rotate(core.gather(keys[i],valid),*rot[:,:idx.size(-1)])
            scores = (local.unsqueeze(-2)*key).sum(-1)/8
            if i:
                selected = record[:,:,pos,depth-i].long()
                allowed = allowed & ~(idx.unsqueeze(-1)==selected.unsqueeze(-2)).any(-1)
                idx = (selected.unsqueeze(-1)*8+torch.arange(8,device=q.device)).flatten(-2)
            logs.append(scores.masked_fill(~allowed,-torch.inf))
            terms.append(core.gather(values[i].float(),valid))
        weight = torch.cat(logs,-1).softmax(-1)
        outputs.append((weight.unsqueeze(-1)*torch.cat(terms,-2)).sum(-2))
    return torch.cat(outputs,2).to(values[0].dtype)


def relative(x,y):
    return float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1.e-12))


def compare(n,dtype,pool,duplicate=False):
    device = 'cuda'
    size = (1,1,n,64)
    q = torch.randn(size,device=device,requires_grad=True)
    k = torch.randn(size,device=device)
    if duplicate:
        k.zero_()
    k.requires_grad_(True)
    v = torch.randn(size,device=device,dtype=dtype,requires_grad=True)
    keys,values,_ = core.build(k,v,pool,8,8)
    rot = rotations(n,device)
    y,trace = apply(q,keys,values,rot)
    expected = oracle(q,keys,values,rot,trace)
    dy = torch.randn_like(y)
    dy[:,:,3*n//4:] = 0
    grad = torch.autograd.grad(y,(q,k,v),dy,retain_graph=True)
    want = torch.autograd.grad(expected,(q,k,v),dy)
    assert all(torch.isfinite(g).all() and not g[:,:,3*n//4:].count_nonzero() for g in grad)
    report = [relative(a,b) for a,b in zip((y,*grad),(expected,*want))]
    print(n,dtype,'duplicate',duplicate,report,flush=True)
    assert max(report)<(.0001 if dtype==torch.float32 else .005)
    if duplicate:
        with torch.no_grad():
            cut = 3*n//4
            k[:,:,cut:] = torch.randn_like(k[:,:,cut:])*10
            v[:,:,cut:] += 10
            keys,values,_ = core.build(k,v,pool,8,8)
            yy,_ = apply(q,keys,values,rot)
            assert torch.equal(y[:,:,:cut],yy[:,:,:cut])
    return report


def gradients(pool):
    torch.manual_seed(4331)
    result = []
    for n in (64,65,1024,4096):
        for dtype in (torch.float32,torch.bfloat16):
            result.append(compare(n,dtype,pool))
    result.append(compare(1024,torch.float32,None,True))
    return result
