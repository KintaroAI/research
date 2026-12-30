"""F237. Independent projection witness, interval inventory and FP64 read."""
from collections import Counter
from hashlib import sha256
import numpy as np
import torch

from forest_attention import cover
from forest_cache import B, Stream
from forest_store import full_read


def digest_tensor(x):
    return sha256(memoryview(x.detach().cpu().contiguous().numpy())).hexdigest()


def observe(model, x):
    """Capture normalized K/V at the QKV hooks before any cache writes.

    This separate evaluator-only pass uses neither Archive nor its page
    addresses. Every projected byte is written to its absolute position.
    """
    stream = Stream(model,'Recent',len(x))
    original = model.embed.weight.new_empty((4,len(x),4,2,64))
    query = model.embed.weight.new_empty((1,4,1,64))

    def hook(i):
        def record(_,args,projection):
            z = projection.reshape(1,4,3,64)
            original[i].index_copy_(0,stream.t,z[:,:,1:])
            if i==3:
                query.copy_(z[:,:,:1])
        return record

    handles = [layer.qkv.register_forward_hook(hook(i)) for i,layer in enumerate(model.layers)]
    try:
        if x.is_cuda:
            stream.capture()
        stream.reset(x)
        z = stream.stream(save=True)
    finally:
        for handle in handles:
            handle.remove()
    return z,original,query


def expected(blocks):
    """Start from the parallel policy. Recursively enumerate complete subtrees."""
    roots, descendants = set(), set()
    for i,w in enumerate((1,1,1,4)):
        n = max(0, blocks-w-1)
        for level,index in cover(n,'Recent'):
            roots.add((i,index<<level,(index+1)<<level))
        roots.update((i,j,j+1) for j in range(n,blocks))
    stack = list(roots)
    while stack:
        i,a,b = stack.pop()
        if b-a>1:
            mid = (a+b)//2
            for key in ((i,a,mid),(i,mid,b)):
                assert key not in descendants and key not in roots
                stack.append(key)
                descendants.add(key)
    return roots,descendants


def exact_reference(raw, query):
    """Explicit float64 scores on the last layer's unpooled witness."""
    q = query.cpu().numpy()[0,:,0].astype(np.float64)
    kv = raw[-1].numpy().astype(np.float64)
    score = np.einsum('hd,thd->ht',q,kv[:,:,0])/8
    mass = np.exp(score-score.max(axis=1,keepdims=True))
    return np.einsum('ht,thd->hd',mass/mass.sum(axis=1,keepdims=True),kv[:,:,1])


def check_walk(bank, layer, block, buffer, pages):
    """Check the address and bytes at every depth and disjoint coverage."""
    walk = bank.open_path(layer,block,buffer)
    active = set(bank.roots[layer])
    data = buffer[:len(walk)].cpu()
    for at in range(0,len(walk),2):
        left,right = walk[at:at+2]
        _,start,mid = left
        end = right[2]
        assert start<=block<end and right==(layer,mid,end)
        assert start+end==2*mid
        active.remove((layer,start,end))
        active.update((left,right))
        assert torch.equal(data[at],pages[left]) and torch.equal(data[at+1],pages[right])
    assert (layer,block,block+1) in active
    pos = 0
    for _,a,b in sorted(active):
        assert a==pos
        pos = b
    assert pos==bank.blocks
    return len(walk)//2


def inspect(bank, original, query, samples):
    """Reconstruct and audit outside the timed reader."""
    roots,descendants = expected(bank.blocks)
    assert roots==set(bank.live) and descendants==set(bank.stored)
    assert sorted(bank.stored.values())==list(range(len(descendants)))
    if original.is_cuda:
        assert bank.host.is_pinned()
    keys = sorted(roots|descendants)
    raw = original.cpu()
    fetched = original.new_empty((len(keys),*bank.shape))
    for slot,key in enumerate(keys):
        bank.fetch(key,fetched[slot])
    data = fetched.cpu()
    pages = dict(zip(keys,data,strict=True))
    assert torch.isfinite(data).all()
    for (i,a,b),page in pages.items():
        span = raw[i,a*B:b*B]
        if b-a==1:
            assert torch.equal(page.view(torch.int32),span.view(torch.int32))
            samples['leaves'].append((page-span).abs().max().item())
        else:
            direct = span.unflatten(0,(B,b-a)).double().mean(1)
            samples['parents'].append((page-direct).abs().max().item())
    buf = original.new_empty((bank.blocks,*bank.shape))
    history = buf.flatten(0,1)
    counts = []
    for i in range(4):
        leaves = sorted(k for k in descendants if k[0]==i and k[2]==k[1]+1)
        # Test a wrong address even though both payloads have the right shape.
        a,b = leaves[:2]
        wrong = pages[b]
        err = (raw[i,a[1]*B:a[2]*B]-wrong).abs().max()
        samples['damage'].append(err.item())
        depths = Counter()
        for block in range(bank.blocks):
            depth = check_walk(bank,i,block,buf,pages)
            depths[depth] += 1
            start = max(0,block*B-17)
            stop = min(len(history),(block+1)*B+23)
            sample = bank.interval(i,start,stop,history[:stop-start])
            assert torch.equal(sample.cpu(),raw[i,start:stop])
            samples['paths'].append(0)
        counts.append({str(k):v for k,v in sorted(depths.items())})
    bank.interval(3,0,len(history),history)
    assert torch.equal(history.cpu(),raw[3])
    actual = full_read(query,history).cpu().numpy()
    expected_y = exact_reference(raw,query)
    samples['full'].extend(np.abs(actual-expected_y).max(axis=1).tolist())
    return dict(depths=counts, all_nodes=digest_tensor(data), original=digest_tensor(raw),
                query=digest_tensor(query), witness_bytes=raw.nbytes,
                host=bank.host.nbytes, full_bytes=history.nbytes,
                stored=len(descendants), live=len(roots), page=bank.host[0].nbytes,
                stored_leaves=sum(b-a==1 for _,a,b in descendants))


def verify_timings(clock):
    """Check the sample population, sizes and reductions independently."""
    times = clock['trials']
    assert [r['arm'] for r in times]==['Active','Archive','Archive','Active']*3
    def median(seq):
        x = sorted(seq)
        n = len(x)
        assert 0 < x[0] <= x[-1] < float('inf')
        return (x[(n-1)//2]+x[n//2])/2
    s = clock['summary']
    for arm in ('Active','Archive'):
        assert s[arm]==median(r['seconds'] for r in times if r['arm']==arm)
    assert s['ratio']==s['Archive']/s['Active']
    assert s['cheap']==(s['ratio']<=1.01)
    _,all_archived = expected(64)
    leaves = {key for key in all_archived if key[1]+1==key[2]}
    schedule = sorted(leaves)
    np.random.default_rng(237).shuffle(schedule)
    assert [tuple(k) for k in clock['leaf_keys']]==schedule
    final = {k for k in leaves if k[0]==3}
    assert set(tuple(k) for k in clock['path_keys'])==final
    assert len(clock['path_pages'])==len(final)
    for (_,a,b),count in zip(clock['path_keys'],clock['path_pages'],strict=True):
        # Each archived ancestor, including the selected leaf, requires a split.
        assert count==2*sum(i==3 and x<=a<b<=y for i,x,y in all_archived)
    lengths = dict(pair=len(all_archived)//2,leaf=len(leaves),path=len(final),gather=64,read=64)
    for kind,n in lengths.items():
        us = clock['us'][kind]
        assert len(us)==n and median(us)==s[kind]['median']
        seq = sorted(us)
        at = .95*(n-1)
        i = int(at)
        assert np.isclose(seq[i]+(seq[i+1]-seq[i])*(at-i),s[kind]['p95'],rtol=1.e-12)
    assert s['pair_ms']==sum(clock['us']['pair'])/1000
