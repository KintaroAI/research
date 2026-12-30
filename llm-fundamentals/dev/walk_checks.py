"""F423. Check the exact recursive choices made inside the fused walk."""
import torch
import recsa_core as core
from recsa_walk import walk


def rotations(n,device):
    freq = torch.arange(n,device=device)[:,None]*10000.**(-torch.arange(32,device=device)/32)
    return torch.stack((freq.cos(),freq.sin()))


def positions(trace, q, keys, rot, equal=False):
    """Follow the kernel's paths with separately rotated query and key.

    Check the ordering boundary in each set actually reached, avoiding
    attribution of a cascaded change to a second independent near tie.
    """
    b,h,t,d = q.shape
    levels = len(keys)-1
    index = torch.arange(t,device=q.device)
    valid_count, greatest, n_flip = 0, 0., 0
    for times in index.split(128):
        bucket = torch.arange(keys[-1].size(-2),device=q.device).expand(b,h,len(times),-1)
        total = torch.zeros_like(bucket[...,0])
        for stage in range(levels):
            level = levels-stage
            current = times[:,None]//8**level
            mask = bucket<=current
            chosen = trace[:,:,times,stage].long()
            keep = chosen<t
            assert torch.equal(keep.sum(-1),mask.sum(-1).clamp_max(8))
            assert ((chosen[...,1:]>chosen[...,:-1]) | ~keep[...,1:]).all()
            assert ((chosen==current).sum(-1)==1).all()
            opened = (chosen.unsqueeze(-2)==bucket.unsqueeze(-1)).any(-1) & mask
            assert torch.equal(opened.sum(-1),keep.sum(-1))
            total += (mask & ~opened).sum(-1)*8**level
            # A direct rotation of both operands, independent of fused dot.
            current_pos = mask.sum(-1)-1
            qr = core.rotate(q[:,:,times],rot[0][current_pos],rot[1][current_pos])
            key = core.gather(keys[level],bucket.clamp_max(keys[level].size(-2)-1))
            kr = core.rotate(key,*rot[:,:bucket.size(-1)])
            score = (qr.unsqueeze(-2)*kr).sum(-1)/8
            least = score.masked_fill(~opened | (bucket==current),torch.inf).amin(-1)
            best = score.masked_fill(~mask | opened,-torch.inf).amax(-1)
            gap = best-least
            greatest = max(greatest,float(gap.max()))
            n_flip += int((gap>0).sum())
            valid_count += gap.numel()
            if equal:
                expected = mask & ((torch.arange(bucket.size(-1),device=q.device)<7)|(bucket==current))
                assert torch.equal(opened,expected)
            bucket = (chosen.unsqueeze(-1)*8+torch.arange(8,device=q.device)).flatten(-2)
        total += (bucket<=times[:,None]).sum(-1)
        assert (total==times+1).all()
    assert greatest<1e-4
    return valid_count,n_flip,greatest


@torch.no_grad()
def paths(model,pools,rows):
    torch.manual_seed(4231)
    checks = {}
    for n in [17,64,129,1024,4097]:
        q,key,val = torch.randn(3,1,1,n,64,device='cuda')
        rot = rotations(n,'cuda')
        ks,vs,_ = core.build(key,val,None,8,8)
        output,trace = walk(q,ks,vs,rot,True)
        if n<=64:
            ref = core.dense_attention(q,key,val,rot)
        else:
            ref = core.sparse(q,key,val,rot)
        error = float((output-ref).abs().max())
        checks['random'+str(n)] = dict(error=error,trace=positions(trace,q,ks,rot))
        assert error<1e-4, (n,error)
    n = 773
    rot = rotations(n,'cuda')
    rot[0].fill_(1)
    rot[1].zero_()
    q,key,val = torch.ones(3,1,1,n,64,device='cuda')
    val.zero_()
    key.zero_()
    ks,vs,_ = core.build(key,val,None,8,8)
    y,tr = walk(q,ks,vs,rot,True)
    checks['equal'] = positions(tr,q,ks,rot,True)
    assert y.count_nonzero()==0
    key[:,:,714].fill_(1000.)
    val[:,:,714].fill_(1.)
    ks,vs,_ = core.build(key,val,None,8,8)
    y,tr = walk(q,ks,vs,rot,True)
    assert (y[:,:,714:,...]>.999).all() and y[:,:,:714].count_nonzero()==0
    x = model.table(rows)
    for i,(layer,pool) in enumerate(zip(model.layers,pools)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,key,v = core.qkv(layer,x)
            ks,vs,_ = core.build(key,v,pool,8,8)
            y,tr = walk(q,ks,vs,model.rot,True)
            x = core.update(layer,x,y)
        checks['real'+str(i)] = positions(tr,q,ks,model.rot)
        if not i:
            key[:,:,513:] = -key[:,:,513:]
            v[:,:,513:] = -v[:,:,513:]
            ks,vs,_ = core.build(key,v,pool,8,8)
            altered,_ = walk(q,ks,vs,model.rot)
            assert torch.equal(altered[:,:,:513],y[:,:,:513])
            assert not torch.equal(altered,y)
    return checks
