"""Independent recursion, explicit attention and gradient checks for F196."""
import json
import math
import random
import sys

import torch

import branch_tree as tree


def winner(x, hi, width):
    """Direct scalar recursion on one head, using absolute token positions."""
    if hi <= 0:
        return -1
    lo = max(0,hi-width)
    keys = x[lo:hi,1,:]
    dist = (keys-keys.mean(0)).square().sum(-1)
    if width == 128:
        return lo + int(dist.argmax())
    a = winner(x,hi-width//2,width//2)
    b = winner(x,hi,width//2)
    return b if a<0 or dist[b-lo] > dist[a-lo] else a


def reference(z,arm,erase=False):
    """Read actual token ranges without prefix sums or compressed indexing."""
    b,t,h,_,d = z.shape
    m,levels = t//128,(t//128-1).bit_length()
    rng = random.Random(196)
    ids = torch.full((b,m,levels,h),-1,dtype=torch.int32)
    y = []
    for i in range(m):
        start = i*128
        bank = []
        for j in range(levels):
            width = 128 << j
            hi = start-width
            lo = max(0,hi-width)
            if erase or hi<=0:
                bank.append(z.new_zeros(b,2,h,2,d))
                continue
            if arm == 'Tree2':
                halves = z[:,lo:hi,:,1:,:].chunk(2,dim=1)
                bank.append(torch.stack([r.mean(1) for r in halves],1))
                continue
            anchors = [rng.randrange(lo,hi) for _ in range(h)]
            entries = []
            for row in range(b):
                pairs = []
                for head in range(h):
                    x = z[row,:,head]
                    ix = winner(x.detach(),hi,width) if arm=='Key' else anchors[head]
                    assert lo <= ix < hi
                    ids[row,i,j,head] = ix
                    rest = torch.cat((x[lo:ix],x[ix+1:hi]))
                    pairs.append(torch.stack((x[ix,1:],rest[:,1:].mean(0))))
                entries.append(torch.stack(pairs,1))
            bank.append(torch.stack(entries))
        if i==0:
            bank.append(z.new_zeros(b,128,h,2,d))
        bank.append(z[:,max(0,start-128):start+128,:,1:,:])
        k,v = torch.cat(bank,dim=1).transpose(1,2).unbind(3)
        q = z[:,start:start+128,:,0,:].transpose(1,2)
        logits = (q @ k.transpose(-2,-1))/math.sqrt(d)
        mask = torch.ones(128,k.size(2),dtype=torch.bool).triu(k.size(2)-127)
        p = torch.softmax(logits.masked_fill(mask,-torch.inf),-1)
        y.append((p@v).transpose(1,2))
    return torch.cat(y,dim=1).flatten(2),ids


def gradient(arm,x):
    z = x.clone().requires_grad_()
    a = tree.attend(z,arm)
    b,known = reference(z,arm)
    if arm != 'Tree2':
        torch.testing.assert_close(tree.indices(z,arm),known)
    probe = torch.randn_like(b)
    da = torch.autograd.grad(a,z,probe)[0]
    db = torch.autograd.grad(b,z,probe)[0]
    torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(da,db,rtol=1e-9,atol=1e-10)
    return dict(forward=float((a-b).detach().abs().max()),backward=float((da-db).abs().max()))


def spikes(m):
    """In each head and row the last block has the largest isolated spike."""
    z = torch.randn(2,m*128,4,3,64,dtype=torch.float32)
    z[...,1,:] = 0
    i = torch.arange(m)[None,:,None]
    b = torch.arange(2)[:,None,None]
    h = torch.arange(4)[None,None,:]
    pos = 128*i+(i*37+h*19+b*5)%128
    z[b,pos,h,1,0] = (i.float()+1)/16
    widths = 1 << torch.arange((m-1).bit_length())
    last = i.reshape(m,1)-widths-1
    target = torch.where((last>=0)[None,:,:,None],pos[:,last.clamp_min(0)],-1)
    return z,target.int()


def fixture(device, dtype, m):
    x,known = spikes(m)
    z = x.to(device=device,dtype=dtype)
    result = tree.indices(z).cpu()
    torch.testing.assert_close(result,known)
    z[...,1,:] = 1
    expected = known.clone()
    for i in range(m):
        for j in range(known.size(2)):
            if i > (1<<j):
                expected[:,i,j] = max(0,i-(2<<j))*128
    torch.testing.assert_close(tree.indices(z).cpu(),expected)
    return dict(distinct=int((known>=0).sum()),tied=int((expected>=0).sum()))


def cpu():
    torch.manual_seed(1961)
    x = torch.randn(2,9*128,2,3,64,dtype=torch.float64)
    scores = {}
    for arm in tree.ARMS:
        scores[arm] = gradient(arm,x)
        erased = tree.attend(x,arm,True)
        torch.testing.assert_close(erased,reference(x,arm,True)[0],rtol=1e-9,atol=1e-10)
        assert float((erased-tree.attend(x,arm)).abs().max()) > 1e-4
        for m in (1,2,3):
            z = x[:1,:m*128,:1]
            torch.testing.assert_close(tree.attend(z,arm),reference(z,arm)[0],rtol=1e-9,atol=1e-10)
    scores['ids'] = fixture('cpu',torch.float32,17)
    for m in (1,2):
        assert tree.indices(x[:,:128*m]).numel()==0 or (tree.indices(x[:,:128*m])==-1).all()
    try:
        tree.attend(x[:,:-1],'Key')
    except ValueError:
        pass
    else:
        raise AssertionError('accepted partial block')
    # All-zero outlier distances should count as ties with perfect retention.
    desc = tree.approximation(x.zero_())
    assert desc['count']==desc['ties']==desc['exact']>0 and desc['retained']==1.
    # Changing late keys and values cannot affect a preceding full prefix.
    z,_ = spikes(9)
    v = z.clone()
    v[:,911:] = -v[:,911:]
    for arm in tree.ARMS:
        a,b = tree.attend(z,arm),tree.attend(v,arm)
        assert torch.equal(a[:,:911],b[:,:911]) and not torch.equal(a[:,911:],b[:,911:])
    return scores


def gpu(dtype):
    torch.manual_seed(1962)
    result = dict(ids=fixture('cuda',dtype,64))
    x,_ = spikes(9)
    for arm in tree.ARMS:
        z = x.to(device='cuda',dtype=dtype).requires_grad_()
        baseline = z.detach().cpu().double().requires_grad_()
        ref,ids = reference(baseline,arm)
        if arm != 'Tree2':
            assert torch.equal(tree.indices(z,arm).cpu(),ids)
        y = tree.attend(z,arm)
        w = torch.randn(ref.shape,dtype=dtype)
        exact = torch.autograd.grad(ref,baseline,w.double())[0]
        g = torch.autograd.grad(y,z,w.cuda())[0].cpu().double()
        diff = float((ref.detach()-y.detach().cpu().double()).abs().max())
        grad = float((g-exact).norm()/exact.norm())
        limit = .02 if dtype==torch.bfloat16 else .0001
        assert diff<limit and grad<limit, (arm,dtype,diff,grad)
        result[arm]=dict(forward=diff,backward_relative=grad)
    return result


def checks(cuda=False):
    result = dict(cpu=cpu())
    if cuda:
        result['fp32']=gpu(torch.float32)
        result['bf16']=gpu(torch.bfloat16)
    return result


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['cuda'])
    print(json.dumps(checks(cuda=len(sys.argv)>1),allow_nan=False,indent=2))
