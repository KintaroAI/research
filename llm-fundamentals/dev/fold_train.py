"""F231. Differentiable Fold128 training path on F157 updates and fixed schedules."""
from hashlib import sha256
from types import MethodType
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import crossed_graph as graph
import fold_front as front

fold = front.old
T, B, STEPS = 8192, 128, 5000
SAVE = (500, 2000, STEPS)
ARMS = ('Dense','Fold128')
ORDER = (('1461','Dense'), ('1461','Fold128'), ('1462','Fold128'), ('1462','Dense'))


def schedule(seed):
    order = np.random.default_rng(231000+int(seed)).permutation(200000)[:2*STEPS]
    assert len(np.unique(order)) == len(order) and 0 <= order.min() <= order.max() < 200000
    return order


def rates():
    return torch.tensor([3e-5*min(1.,i/100) for i in range(1,STEPS+1)], dtype=torch.float32)


def batches(train, seed):
    """An extra input byte bridges each consecutive row. Target intervals never overlap."""
    assert train.dtype == np.uint8 and train.shape == (200000*T+1,)
    idx = schedule(seed)
    data = np.lib.stride_tricks.sliding_window_view(train,T+1)[::T][idx]
    assert data.shape==(2*STEPS,T+1)
    np.testing.assert_array_equal(data[:,0],train[idx*T])
    np.testing.assert_array_equal(data[:,-1],train[(idx+1)*T])
    return torch.from_numpy(data.reshape(STEPS,2,T+1)), dict(
        order=sha256(idx).hexdigest(), bytes=sha256(data).hexdigest())


def attend(z,prior):
    """F220 prefix sums in FP32, BF16 group means and attention. Same F223 boundaries."""
    z = fold.offset._shape(z)
    b,t,h,_,d = z.shape
    first,n = fold.shape(t,prior)
    early = fold.crossed.attend(z[:,:first],'dense')
    if not n:
        return early
    ids,inv,bias = fold.geometry(n,first,'Fold128',torch.float32,z.device)
    x = z.transpose(0,1).reshape(t,b*h,3,d)
    kv = x[:,:,1:]
    remote = fold.gather(kv.float(),ids,inv).to(z.dtype)
    local = kv[B:].unfold(0,first,B).movedim(-1,1)
    k,v = torch.cat((remote,local),1).transpose(1,2).unbind(3)
    q = x[first:,:,0].reshape(n,B,b*h,d).transpose(1,2)
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=bias.to(z.dtype))
    return torch.cat((early,y.transpose(1,2).reshape(n*B,b,h*d).transpose(0,1)),1)


def layer(self,x,kind):
    assert kind=='dense'
    x = x+self.out(attend(self.qkv(self.norm1(x)),self.fold_prior))
    return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(m,arm):
    assert arm in ARMS
    fold.install(m,arm)
    if arm=='Fold128':
        for block in m.layers:
            block.forward = MethodType(layer,block)
    return m.train().requires_grad_(True)


def explicit(z, prior):
    """Direct FP64 oracle for the last 128 outputs of one head, including count bias."""
    flat = z[0,:,0]
    t = len(flat)
    c = t-(prior+1)*B
    groups = torch.from_numpy(front.audit223.labels(c,'Fold128')).to(z.device)
    sizes = torch.bincount(groups)
    assert sizes.min()>0
    # Average each key and value by membership, without a prefix scan or endpoint gather.
    means = z.new_zeros((len(sizes),2,64)).index_add_(0,groups,flat[:c,1:])
    k,v = torch.cat((means/sizes[:,None,None],flat[c:,1:])).unbind(1)
    score = flat[-B:,0] @ k.T / 8
    score = score+F.pad(sizes.double().log(),(0,t-c))
    future = torch.ones_like(score,dtype=torch.bool).triu(len(k)-B+1)
    return score.masked_fill(future,-torch.inf).softmax(1) @ v


def derivative(prior,device='cuda',length=T):
    """Compare values and each Q/K/V gradient on nonuniform count and singleton groups."""
    rng = torch.Generator(device=device).manual_seed(231+prior)
    z = torch.randn(1,length,1,3,64,generator=rng,device=device,dtype=torch.bfloat16)
    direction = torch.randn(B,64,generator=rng,device=device,dtype=torch.bfloat16)
    low = z.requires_grad_(True)
    high = z.detach().double().requires_grad_(True)
    actual = attend(low,prior)[0,-B:]
    exact = explicit(high,prior)
    ga, = torch.autograd.grad(actual,low,direction)
    ge, = torch.autograd.grad(exact,high,direction.double())
    def rel(a,b):
        denom = b.norm()
        assert denom>0
        return float(((a.double()-b).norm()/denom).detach())
    return rel(actual,exact),[rel(a,b) for a,b in zip(ga.unbind(3),ge.unbind(3),strict=True)]


def forward(m,tokens):
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]), \
            torch.autocast('cuda',dtype=torch.bfloat16):
        return m(tokens)


class Step(graph.Step):
    """F144 graph reset and fused F157 AdamW. Permit efficient SDPA with count bias."""
    def compute(self):
        self.opt.zero_grad(set_to_none=True)
        logits = forward(self.model,self.batch[:,:-1])
        value = F.cross_entropy(logits.float().flatten(0,1),self.batch[:,1:].flatten())
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        self.opt.step()
        return torch.stack((value.detach(),norm.detach()))


def fresh(update, original):
    assert torch.equal(graph.flat(update.model),original)
    assert len(update.opt.state)==len(list(update.model.parameters()))
    assert not any(torch.count_nonzero(buf) for state in update.opt.state.values()
                   for buf in state.values())


def check_step(update,i,batch,lr):
    assert torch.equal(update.batch,batch) and torch.equal(update.lr,lr)
    assert all(int(state['step'])==i for state in update.opt.state.values())


def pilot(m,x):
    cut = 6551
    a = x[0,:,:-1].long()
    b = a.clone()
    b[:,cut:] = (a[:,cut:]+137)%256
    with torch.no_grad():
        delta = (forward(m,a)-forward(m,b)).abs()
        past = float(delta[:,:cut].max())
        changed = float(delta[:,cut].max(-1).values.min())
    initial = graph.flat(m)
    update = Step(m,x[0])
    fresh(update,initial)
    lr = rates().cuda()
    log = torch.empty((len(x),2),device='cuda')
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(len(x)):
        log[i].copy_(update(x[i],lr[i]))
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    check_step(update,len(x),x[-1],lr[len(x)-1])
    assert torch.isfinite(log).all() and (log>0).all()
    distance = float((graph.flat(m)-initial).norm())
    assert np.isfinite(distance) and distance>0
    return dict(future=past,visible=changed,optimizer=0,seconds=seconds,
                steps=len(x),distance=distance)


def fit(out,m,key,inputs):
    """Train without interleaved model evaluation. Save all three states to fresh paths."""
    x,lr = inputs.cuda(),rates().cuda()
    assert len(x)==len(lr)==STEPS
    before = graph.flat(m)
    update = Step(m,x[0])
    fresh(update,before)
    del before
    log = torch.empty((STEPS,2),device='cuda')
    snapshots = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for j in range(STEPS):
        log[j].copy_(update(x[j],lr[j]))
        i = j+1
        if i%100==0:
            assert torch.isfinite(log[j-99:i]).all()
        if i in SAVE:
            check_step(update,i,x[j],lr[j])
            assert torch.isfinite(graph.flat(m)).all()
            path = out/f'{key}-{i}.pt'
            assert not path.exists()
            torch.save(m.state_dict(),path)
            snapshots[str(i)] = graph.digest(path)
            print(key,i,round(time.perf_counter()-start,2),'s',log[i-100:i].mean(0).tolist(),flush=True)
    assert (log>0).all()
    return dict(states=snapshots,seconds=time.perf_counter()-start,
                peak=torch.cuda.max_memory_allocated(),updates=log.tolist())
