"""F456. Cache layout, tie order and causal frontier controls."""
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from recsa_stream import Records,ReaderCache,full,rotations,core


def visible(cache):
    return [(x[:,:,:n].clone(),y[:,:,:n].clone())
            for m in cache.memory for x,y,n in zip(m.ks,m.vs,m.writes,strict=True)]


def stable(cache,before):
    after = visible(cache)
    for (a,b),(k,v) in zip(before,after,strict=True):
        assert torch.equal(k[:,:,:a.size(2)],a) and torch.equal(v[:,:,:b.size(2)],b)


@torch.no_grad()
def synthetic(pool):
    torch.manual_seed(4561)
    n = 4096
    rot = rotations(64,'cuda')
    q,k,v = torch.randn(3,1,4,n,64,device='cuda')
    v = v.bfloat16()
    points = sorted(set([0,6,7,8,9,61,62,63,64,65,510,511,512,513,1023,4094,4095]+list(range(0,n,71))))
    worst = 0.
    for tie in [False,True]:
        keys = torch.zeros_like(k) if tie else k
        ks,vs,_ = core.build(keys,v,pool,8,8)
        ref,paths = full.walk(q,ks,vs,rot,True)
        mem = Records(1,4,n,'cuda',fill=19.)
        observed,parents = [],[]
        for i in range(n):
            mem.append(keys[:,:,i:i+1],v[:,:,i:i+1],pool)
            if i in points:
                y,p = mem.walk(q[:,:,i:i+1],rot,True)
                observed.append(y)
                parents.append(p)
            if (i+1) in (8,64,512,4096):
                for j,num in enumerate(mem.writes):
                    if num:
                        torch.testing.assert_close(mem.ks[j][:,:,:num],ks[j][:,:,:num],atol=1.e-5,rtol=1.e-5)
                        assert torch.equal(mem.vs[j][:,:,:num],vs[j][:,:,:num])
        assert mem.writes==[4096,512,64]
        error = float((torch.cat(observed,2).float()-ref[:,:,points].float()).abs().max())
        assert error<=.01,error
        worst = max(worst,error)
        if tie:
            assert torch.equal(torch.stack(parents,2),paths[:,:,points])
        # Two sets of incomplete nodes get unrelated values. All are masked out.
        for i in [8,63,64,513,1279]:
            outputs = []
            for fill in [-11.,31.]:
                part = Records(1,4,n,'cuda',fill=fill)
                part.load([x[:,:,:i//8**j] for j,x in enumerate(ks)],
                          [x[:,:,:i//8**j] for j,x in enumerate(vs)])
                part.append(keys[:,:,i:i+1],v[:,:,i:i+1],pool)
                outputs.append(part.walk(q[:,:,i:i+1],rot)[0])
            assert torch.equal(*outputs)
    print('Synthetic maximum absolute error',worst,flush=True)
    return worst


@torch.no_grad()
def full_read(model,pools,ids,steps):
    with torch.autocast('cuda',dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if pools is None:
            h = model.hidden(model.table(ids))
        else:
            h = full.hidden(model,ids,pools)
        return model.read(h[:,-steps:]).float()


@torch.no_grad()
def replay(model,pools,ids,steps):
    n = ids.size(1)
    cache = ReaderCache(model,pools,n)
    cache.prefill(ids[:,:n-steps])
    base = cache.summary()
    snapshot = visible(cache)
    z = []
    for i in range(n-steps,n):
        state = cache.append(ids[:,i:i+1])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z.append(model.read(state))
    stable(cache,snapshot)
    last = cache.summary()
    last['initial'] = base['writes']
    return torch.cat(z,1).float(),last


@torch.no_grad()
def real(model,pools,ids):
    n = 1024
    model.rot = rotations(n,'cuda')
    ids = ids[:,:n].contiguous()
    copy = ids.clone()
    copy[:,1009:] = (copy[:,1009:]+127)%10000
    a = full_read(model,pools,ids,16)
    b = full_read(model,pools,copy,16)
    assert torch.equal(a[:,0],b[:,0])
    values = []
    for variant,fill in [(ids,0.),(copy,2.)]:
        cache = ReaderCache(model,pools,n,fill=fill)
        cache.prefill(variant[:,:1008])
        h = cache.append(variant[:,1008:1009])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            values.append(model.read(h).float())
    assert torch.equal(*values)
    p = a[:,0].double().log_softmax(-1)
    z = values[0][:,0].double().log_softmax(-1)
    gap = float(((p-z)*p.exp()).sum()/torch.log(torch.tensor(2.)))
    assert gap<.01,gap
    print('First append KL bits',gap,flush=True)
    return gap
