"""F548 CPU checks for all-source top-16 retrieval, matched schedules and checkpoint choice."""
import numpy as np
import torch

from audit257 import digest,load
from audit545 import unit

eq = np.testing.assert_array_equal
PARTS = {'Combine':slice(None),'Signal':slice(4),'Words':slice(4,None)}


def membership(new,old,f540,pilot=False):
    bank = np.load(f540/'fit.npz')
    keys,queries = bank['keys'].astype(float),bank['v']
    stats = {}
    for s,part in [('Train',slice(0,49152)),('Val',slice(49152,None))]:
        k,q = keys[part],unit(queries[part])
        ids,scores = new[s+'_ids'],new[s+'_values']
        m = len(k)
        assert ids.shape==scores.shape==(m,17) and ids.min()>=0 and ids.max()<m
        assert np.all(np.diff(np.sort(ids),axis=1)>0) and np.max(np.diff(scores,axis=1))<=0
        own = (ids[:,:16]==np.arange(m)[:,None]).any(1)
        tie = scores[:,15]==scores[:,16]
        rows = np.flatnonzero(own&~tie)
        eq(rows,new[s+'_found'])
        eq(np.sort(ids[rows,:16]),np.sort(old[s+'_ids'][rows]))
        if pilot:
            check = np.r_[rows[:64],np.flatnonzero(~own)[:64]]
            assert len(check)==128
        else:
            check = np.arange(m)
        # Reprice all eligible and all rejected rows in FP64. The FP32 boundary
        # determines admission. No unselected score may exceed it beyond rounding.
        for begin in range(0,len(check),128):
            x = check[begin:begin+128]
            z = q[x]@k.T
            saved = np.take_along_axis(z,ids[x],axis=1)
            np.testing.assert_allclose(saved,scores[x],atol=2.e-6,rtol=0)
            z[np.arange(len(x))[:,None],ids[x]] = -np.inf
            assert np.all(z.max(1)<=scores[x,16]+2.e-6)
        stats[s] = dict(found=int(own.sum()),ties=int(tie.sum()),ambiguous=int((own&tie).sum()),
                        eligible=len(rows))
    count = len(new['Train_found'])
    eq(new['Found_rows'],new['Train_found'])
    eq(new['Forced_rows'],np.random.default_rng(5481).choice(49152,count,replace=False))
    seed = np.random.default_rng(5452)
    flat = new['batch'].ravel()
    assert len(flat)==3072*256 and np.ptp(np.bincount(flat))<=1
    for lo in range(0,len(flat),count):
        piece = flat[lo:lo+count]
        eq(seed.permutation(count)[:len(piece)],piece)
    if pilot:
        return
    k,q = keys[:49152],unit(queries[:49152])
    for name in ('Forced','Found'):
        rows = new[name+'_rows']
        freq = np.zeros((2,16),int)
        for lo in range(0,len(rows),256):
            group = rows[lo:lo+256]
            y = old['Train_y'][group]
            slots = old['Train_ids'][group]
            eq(slots[np.arange(len(group)),y],group)
            cos = old['Train_x'][group,:,0]
            z = (q[group,None]*k[slots]).sum(2)
            for j,sim in enumerate([z,cos]):
                r = (sim>np.take_along_axis(sim,y[:,None],axis=1)).sum(1)
                freq[j] += np.bincount(r,minlength=16)
        stats[name] = dict(size=len(rows),dot=freq[0].tolist(),cosine=freq[1].tolist())
    stats['overlap'] = len(set(new['Forced_rows'])&set(new['Found_rows']))
    return stats


def training(out,record,fit,r):
    selected = {}
    initial = {}
    for name in ('Found','Forced'):
        rows = record[name+'_rows']
        matrix = fit['Train_x'][rows].astype('f8')
        mean,sd = matrix.mean((0,1)),matrix.std((0,1))
        eq(record[name+'_mean'],mean)
        eq(record[name+'_sd'],sd)
        val = (fit['Val_x']-mean)/sd
        answer = fit['Val_y']
        for arm,sl in PARTS.items():
            key = name+arm
            s = r['training'][key]
            assert digest(out/f'{key}.npy')==s['trace']
            m = np.load(out/f'{key}.npy')
            assert m.shape==(3072,2) and np.isfinite(m).all()
            best = min([192,768,1536,3072],key=lambda j:s['eval'][str(j)]['found'][0])
            assert s['best']==best
            for j in (0,192,768,1536,3072):
                path = out/f'{key}-{j}.pt'
                assert digest(path)==s['hashes'][str(j)]
                p = torch.load(path,map_location='cpu',weights_only=True)
                if j==0 and name=='Found':
                    initial[arm] = p
                if j==0:
                    assert all(torch.equal(w,initial[arm][t]) for t,w in p.items())
                if j==3072:
                    assert any(not torch.equal(w,initial[arm][t]) for t,w in p.items())
                if j==best or j==3072:
                    state = {t:w.numpy().astype(float) for t,w in p.items()}
                    if j==best:
                        selected[key] = state
                    if j==3072:
                        selected[name+'Last'+arm] = state
                x = torch.from_numpy(val[:,:,sl].astype('f4'))
                h = torch.nn.functional.gelu(x@p['0.weight'].T+p['0.bias'])
                z = (h@p['2.weight'].T+p['2.bias'])[:,:,0].numpy().astype(float)
                target = z[np.arange(len(z)),answer]
                nll = np.logaddexp.reduce(z,axis=1)-target
                alternative = z.copy()
                alternative[np.arange(len(z)),answer] = -np.inf
                close = abs(alternative.max(1)-target)<2.e-5
                for split,g in [('found',record['Val_found']),('forced',np.arange(len(val)))]:
                    loss,first,n = s['eval'][str(j)][split]
                    assert n==len(g) and abs(loss-nll[g].mean())<5e-6
                    # Only near-ties may change an argmax between CPU and GPU.
                    assert abs((z[g].argmax(1)==answer[g]).sum()-first)<=close[g].sum()
    return selected
