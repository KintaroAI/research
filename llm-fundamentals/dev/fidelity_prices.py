"""F498. Score all vocabulary entries, retaining a few complete rows for CPU audit."""
import numpy as np
import torch

import subword_policy as policy

AT = np.array([0, 255, 2047, 3072, 4095])
WIDTH = 4096
VOCAB = 10000
LOG2 = np.log(2.)
eq = np.testing.assert_array_equal


def compare(dense, other, actual):
    """FP32 forward passes, FP64 probabilities. KL direction is Full to alternative."""
    assert dense.shape == other.shape and dense.ndim == 2 and actual.shape == dense.shape[:1]
    assert dense.dtype == other.dtype == torch.float32
    logp = torch.log_softmax(dense.double(),dim=1)
    logq = logp if dense is other else torch.log_softmax(other.double(),dim=1)
    kl = (logp.exp()*(logp-logq)).sum(1)/LOG2
    bit = -logq.gather(1,actual[:,None]).flatten()/LOG2
    return logp,logq,kl,bit


def numpy_reference(reference, alt, target):
    """Independent stable normalization for small FP32 archives."""
    def logprobs(z):
        x = z.astype('f8')-z.astype('f8').max(1,keepdims=True)
        return x-np.log(np.exp(x).sum(1,keepdims=True))
    a,b = logprobs(reference),logprobs(alt)
    kl = (np.exp(a)*(a-b)).sum(1)/LOG2
    loss = -b[np.arange(len(b)),target]/LOG2
    return a,b,kl,loss


def cpu_check(full,alt,target):
    tensors = compare(full,alt,target)
    arrays = numpy_reference(*(x.cpu().numpy() for x in (full,alt,target)))
    for a,b in zip(tensors,arrays,strict=True):
        np.testing.assert_allclose(a.cpu().numpy(),b,atol=1.e-11,rtol=0)
    return float(np.max(np.abs(tensors[2].cpu().numpy()-arrays[2])))


def measure(ref,z,target):
    assert ref.shape == z.shape == (WIDTH,VOCAB)
    assert torch.isfinite(z).all()
    legacy = policy.price(z,target)
    pieces = []
    for a,b,y in zip(ref.split(256),z.split(256),target.split(256),strict=True):
        _,_,kl,loss = compare(a,b,y)
        pieces.append(torch.stack((kl,loss)))
    d,cost = torch.cat(pieces,dim=1).cpu().numpy()
    assert np.isfinite(d).all() and np.isfinite(cost).all()
    assert d.min() >= -1.e-10 and cost.min() >= 0.
    assert np.abs(cost-legacy['bits']).max() < 1.e-4
    return dict(kl=d,bits=cost,legacy=legacy['bits'],choice=legacy['choice'],
                logits=z[AT.tolist()].cpu().numpy())


def qualification(model,row,saved):
    """On the original first report row only, repeat all methods and corrupt its suffix."""
    x, target = row[None,:-1],row[1:]
    eq(target.cpu().numpy(),saved['target'][0])
    ref = policy.forward(model,x,'Full')
    assert torch.equal(model(x)[0],ref)
    altered = x.clone()
    altered[:,3053:] = (altered[:,3053:]+307)%10000
    result = {}
    for k in policy.ALL:
        z = ref if k == 'Full' else policy.forward(model,x,k)
        raw = measure(ref,z,target)
        eq(raw['legacy'],saved[k+'_bits'][0],strict=True)
        eq(raw['choice'],saved[k+'_choice'][0],strict=True)
        changed = policy.forward(model,altered,k)
        assert torch.equal(z[:3053],changed[:3053]) and not torch.equal(z[3053:],changed[3053:])
        idx = AT.tolist()
        gap = cpu_check(ref[idx],z[idx],target[idx])
        result[k] = dict(cpu_kl_gap=gap,min_kl=float(raw['kl'].min()),
                         repriced=float(np.max(np.abs(raw['bits']-raw['legacy']))))
    return result


def score(model,rows,reverse):
    """No reuse of a hidden state across windows or across substitutions."""
    n = len(rows)
    dims = (len(policy.ALL),n,WIDTH)
    data = dict(target=rows[:,1:].cpu().numpy(), text=rows[:,:-1].cpu().numpy(),
                choice=np.empty(dims,'i2'), legacy=np.empty(dims), bits=np.empty(dims),
                kl=np.empty(dims), logits=np.empty((*dims[:2],len(AT),VOCAB),'f4'))
    for i in (reversed(range(n)) if reverse else range(n)):
        x,target = rows[i,None,:-1],rows[i,1:]
        ref = policy.forward(model,x,'Full')
        for m,name in enumerate(policy.ALL):
            z = ref if m == 0 else policy.forward(model,x,name)
            row = measure(ref,z,target)
            for k,v in row.items():
                data[k][m,i] = v
            del z
        del ref
        if i%8 == 0:
            print('Window',i,'of',n,flush=True)
    assert not data['kl'][0].any()
    return data
