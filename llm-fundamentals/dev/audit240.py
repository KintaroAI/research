"""F240. Recount positions, path contributions, all decisions and work."""
from itertools import permutations

import numpy as np
import torch

import audit236
import key4_kernel as kernel
import path_attention as path

T,B = 8192,128
ARMS = ('Dense','Recent','Key4')


def layout(t=T):
    """Recover the chronological interval of every heap node read by the base."""
    ids,count,codes,widths = kernel.layout(t)
    for j in range(t//B):
        q = (j+1)*B-1
        a,l = path.ranges(q)
        audit236.check_cover(a,l,q)
        if j>=5:
            n = j-5
            mask = l>0
            assert np.array_equal(mask, np.arange(len(l))<count[n])
            old = ids[n,ids[n]>0]
            starts = (old[:,None]*B+np.arange(B)).reshape(-1)
            actual = (t+a)>>l
            assert np.array_equal(starts,actual[:-5*B])
            assert np.array_equal(codes[n,:count[n]],actual[mask])
            assert np.array_equal(widths[n,:count[n]],1<<l[mask])
            # Recursively descending always stays inside the chosen entry.
            for u,v,w in zip(a[mask],1<<l[mask],actual[mask],strict=True):
                assert int(w)*int(v)==t+u and u+v<=(j-4)*B
        else:
            assert not l.any()
        yield 0


def rows(model,tokens,samples):
    """Audited output is the tensor passed to the last output projection."""
    data = {}
    def observe(_,args,z):
        data['qkv'] = z.unflatten(-1,(4,3,64))
    def result(_,args):
        data['out'] = args[0]
    block = model.layers[-1]
    handles = [block.qkv.register_forward_hook(observe),block.out.register_forward_pre_hook(result)]
    try:
        logits = model(tokens)
        assert logits.shape==(*tokens.shape,256) and torch.isfinite(logits).all()
    finally:
        for h in handles:
            h.remove()
    # Exact window, first compressed block, long carries and last byte.
    points = [0,255,639,640,895,896,1023,2048,35*B+127,36*B,37*B+1,8191]
    pi = points*len(tokens)
    bi = [i for i in range(len(tokens)) for _ in points]
    qkv = data['qkv']
    bank = path.Archive(qkv,bi,pi)
    reference,a,l = bank.read('Key4')
    base = bank.read('Base')[0]
    samples['damage'].append((reference-base).abs().max().item())
    y = data['out'][bi,pi]
    source = qkv.cpu().numpy()
    for j,(b,q) in enumerate(zip(bi,pi,strict=True)):
        rows = slice(4*j,4*j+4)
        oracle = audit236.direct(source[b],q,a[rows].cpu().numpy(),l[rows].cpu().numpy())
        e = np.abs(y[j].cpu().numpy()-oracle).reshape(4,64).max(1)
        samples['row'].extend(e.tolist())


def decisions(data):
    """Count all two-way preferences without using the scorer."""
    all_fidelity = all_quality = all_speed = True
    for one in data['results'].values():
        rec = one['records']
        matches = {}
        for arm,r in rec.items():
            assert len(r['text']['windows'])==32
            assert abs(np.mean(r['text']['windows'])-r['text']['bpb'])<1e-10
            scores = np.asarray(r['scores'])
            assert scores.shape==(128,2,2) and np.isfinite(scores).all()
            good = scores[:,0,0]>scores[:,0,1]
            other = scores[:,1,1]>scores[:,1,0]
            matches[arm] = good & other
            assert sum(matches[arm])==r['both']
            assert abs((scores[:,0,0]+scores[:,1,1]).mean()/2+r['correct_bits'])<1e-9
        key,ref = rec['Key4'],rec['Recent']
        diff = matches['Key4'].astype(int)-matches['Recent'].astype(int)
        assert key['vs_recent']['won']==int(sum(diff>0))
        assert key['vs_recent']['lost']==int(sum(diff<0))
        idx = np.random.default_rng(240).integers(0,128,(5000,128))
        lower = np.percentile(diff[idx].mean(1),2.5)
        assert abs(key['vs_recent']['ci'][0]-lower)<1e-10
        all_quality &= (diff.mean()>=.05 and lower>0 and
                        key['text']['bpb']-ref['text']['bpb']<=.005)
        fidelity = key['f236']
        all_fidelity &= (fidelity['max']<=.001 and not fidelity['pair_flips']
                         and not fidelity['preference_flips'])
        trials = one['timing']['trials']
        assert [tuple(x['arm'] for x in t) for t in trials]==list(permutations(ARMS))
        ratios = []
        for trial in trials:
            times = {r['arm']:r['seconds'] for r in trial}
            ratios.append(times['Dense']/times['Key4'])
        speed = (sorted(ratios)[2]+sorted(ratios)[3])/2
        assert abs(speed-one['timing']['summary']['Key4']['speedup'])<1e-10
        all_speed &= speed>=1.25
        cost = one['work']
        starts = cost['starts']
        assert sum(starts.values())==(8192-896)*32*4*4
        assert cost['splits']==sum((int(k).bit_length()-1)*n for k,n in starts.items())
        assert cost['padded']>=cost['dots']>=cost['live']
    assert (data['fidelity'],data['quality'],data['speed'])==(all_fidelity,all_quality,all_speed)
