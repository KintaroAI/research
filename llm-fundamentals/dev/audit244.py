"""F244. Independent covers, materialized-head references and timing checks."""
from itertools import permutations
import numpy as np
import torch

import audit230
import path_attention as path
import precision_kernel as kernel

B = kernel.B
T = 8192
LENGTHS = (2048,4096,8192,16384,32768)
ORDERS = tuple(permutations(kernel.ARMS))


def layouts():
    for t in LENGTHS:
        for prior in (1,4):
            table,levels,lengths,rank,offsets = kernel.layout(t,prior)
            total = 0
            for block in range(t//B):
                n = max(0,block-prior)
                spans = audit230.ranges(n,'Recent')+[1]*(block-n)
                assert lengths[block]==len(spans)+1
                assert table[block,0]==t//B+block and levels[block,0]==0
                first = 0
                for i,w in enumerate(spans,1):
                    assert 1<<int(levels[block,i])==w
                    assert (first+t//B)==w*int(table[block,i])
                    first += w
                assert first==block and offsets[block]==total
                assert rank[block]==B*sum(w>1 for w in spans)
                total += rank[block]
                yield 0


def materialize(z):
    """CPU reconstruction of all levels, rounding only at page boundaries."""
    values = [z[:, :, 1:].cpu().float()]
    while len(values[-1])>1:
        x = values[-1]
        mean = (x[::2]+x[1::2])*.5
        values.append(mean.bfloat16().float())
    return torch.cat([values[-1],*reversed(values)]).numpy()


def cover(q,prior,trace):
    """Build the actual disjoint cover directly from selected paths."""
    n = max(0,q//B-prior) if prior is not None else 0
    first = 0
    keys = []
    for w in audit230.ranges(n,'Recent'):
        left = (T+first)//w
        keys.extend(range(left,left+B))
        first += w*B
    assert first==n*B
    keys.extend(range(T+first,T+q+1))
    if trace is not None and q>=7*B:
        for parent,leaf in trace:
            assert 0<parent<T<=leaf<2*T
            keys.remove(parent)
            keys.append(leaf)
            while leaf!=parent:
                assert leaf>parent
                keys.append(leaf^1)
                leaf //= 2
    ids = np.asarray(keys,dtype=np.int64)
    width = T>>(np.floor(np.log2(ids)).astype(int))
    start = ids*width-T
    order = np.argsort(start)
    assert width.sum()==q+1
    assert np.array_equal(start[order],width[order].cumsum()-width[order])
    return ids,width


def rms(z,y,prior,trace):
    """Direct FP64 softmax on BF16 states. Entire sampled heads are checked."""
    heap = materialize(z)
    q = z[:,:,0].cpu().double().numpy()
    y = y.cpu().double().numpy()
    actual,ref = [],[]
    for pos in (767,895,896,1222,2560,4607,4608,5781,7811,8191):
        for h in range(4):
            branch = trace[pos,h] if trace is not None else None
            ids,w = cover(pos,prior,branch)
            kv = heap[ids,h].astype(np.float64)
            score = kv[:,0]@q[pos,h]/8+np.log(w)
            p = np.exp(score-score.max())
            ref.append((p/p.sum())@kv[:,1])
            actual.append(y[pos,h])
    delta = np.asarray(actual)-ref
    return float(np.linalg.norm(delta)/np.linalg.norm(ref))


def routes(z,trace,bi,pi):
    """Repeat F236 on identical rounded K/V. Order within the top four is immaterial."""
    b,t,h,_,_ = z.shape
    assert z.dtype==torch.bfloat16 and t==T
    bank = path.Archive(z,bi,pi)
    # F236's means are built in the original projection dtype. Re-score
    # these exact stored keys at FP32, including both children at each fork.
    bank.kv = bank.kv.float()
    bank.q = bank.q.float()
    bank.z = bank.dots(bank.a,bank.l)
    eligible = (bank.l>0).any(1)
    picked = bank.z.masked_fill(bank.l<=0,-torch.inf).topk(4,1).indices
    a,l = bank.a.gather(1,picked),bank.l.gather(1,picked)
    parent = (a+T)>>l.clamp_min(0)
    positions,_,_ = bank.descend('Key4')
    expected = torch.stack((parent,positions[:,-4:]+T),-1)[eligible]
    used = trace.view(t,b,h,4,2)[pi,bi].reshape(-1,4,2)[eligible]
    assert (used[:,:,0].sort(1).values.diff(dim=1)>0).all()
    good = (used[:,:,None]==expected[:,None]).all(3).any(2)
    return int(good.sum()),good.numel()


def watch(model,arm,tokens,samples,bi,pi):
    """Project real pilot bytes. Capture each attention tensor before its output map."""
    record,qkv,heads = {},{},{}
    kernel.install(model,arm,record=record)
    def projected(i):
        def hook(layer,args,z):
            qkv[i] = z.unflatten(-1,(4,3,64))
        return hook
    def output(i):
        def hook(layer,args):
            heads[i] = args[0].unflatten(-1,(4,64))
        return hook
    hooks = []
    for i,layer in enumerate(model.layers):
        hooks.append(layer.qkv.register_forward_hook(projected(i)))
        hooks.append(layer.out.register_forward_pre_hook(output(i)))
    try:
        with kernel.precision():
            c = torch.backends.cuda
            assert c.flash_sdp_enabled() and not c.math_sdp_enabled()
            assert not c.mem_efficient_sdp_enabled() and not c.cudnn_sdp_enabled()
            logits = model(tokens)
    finally:
        for hook in hooks:
            hook.remove()
    assert logits.dtype==torch.bfloat16 and torch.isfinite(logits).all()
    assert all(x.dtype==torch.bfloat16 for x in [*qkv.values(),*heads.values()])
    samples['precision'].append(0)
    paths = None
    if arm=='Key4':
        good,n = routes(qkv[3],record['paths'],bi,pi)
        assert n>0
        samples['paths'].append(good/n)
        paths = record['paths'][:,:4].cpu().numpy()
        base = kernel.attend(qkv[3],4)
        samples['damage'].append((heads[3].flatten(-2).float()-base.float()).abs().max().item())
    for i in range(4):
        prior = None if arm=='Dense' else 4 if i==3 else 1
        samples['rms'].append(rms(qkv[i][0],heads[i][0],prior,paths if i==3 else None))
    kernel.install(model,arm)


def verify(data,ref):
    paths = quality = speed = True
    for seed,one in data['results'].items():
        for name,clock in one['timing'].items():
            trials = clock['trials']
            assert [tuple(r['arm'] for r in t) for t in trials]==list(ORDERS)
            for arm in kernel.ARMS:
                times = [{r['arm']:r['seconds'] for r in t} for t in trials]
                ratio = sorted(row['Dense']/row[arm] for row in times)
                assert abs((ratio[2]+ratio[3])/2-clock['summary'][arm]['speedup'])<1e-10
                if name==str(T) and arm=='Key4':
                    speed &= (ratio[2]+ratio[3])/2>=1.25
        rec = one['records']
        decisions = {}
        for a,r in rec.items():
            scores = np.array(r['scores'])
            orig = np.array(ref[seed]['records'][a]['scores'])
            assert scores.shape==(128,2,2)
            good = (scores[:,0,0]>scores[:,0,1]) & (scores[:,1,1]>scores[:,1,0])
            old = (orig[:,0,0]>orig[:,0,1]) & (orig[:,1,1]>orig[:,1,0])
            assert int(good.sum())==r['both']
            assert int((good!=old).sum())==r['fp32']['pair_flips']
            decisions[a] = good.astype(int)
            assert abs(r['text']['bpb']-np.mean(r['text']['windows']))<1e-10
        gain = decisions['Key4']-decisions['Recent']
        picks = np.random.default_rng(244).integers(0,128,(5000,128))
        lower = np.percentile(gain[picks].mean(1),2.5)
        assert abs(lower-rec['Key4']['vs_recent']['ci'][0])<1e-10
        k = rec['Key4']['text']['bpb']
        base = ref[seed]['records']['Key4']['text']['bpb']
        quality &= gain.mean()>=.05 and lower>0 and k<=min(rec['Recent']['text']['bpb'],base)+.005
        match = one['paths']
        assert match['total']>0
        paths &= match['matched']/match['total']>=.999
    assert (bool(paths),bool(quality),bool(speed))==(data['paths'],data['quality'],data['speed'])
