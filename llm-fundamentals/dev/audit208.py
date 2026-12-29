"""F208. Rebuild profile choices, sampled direct means, costs and aggregate scores."""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)


def ranked(width,s):
    d = np.log2(width/32)
    k = np.floor(s*4)
    return [np.argsort(-v,kind='stable') for v in (d,-d,k,k+d,k+3*d)]


def counts(order,shape):
    c = len(order)
    p = np.full(c,8)
    k = c//[8,4,7,5][shape]
    p[order[:k]] = 16 if shape<2 else 32
    need = int(p.sum()-8*c)
    low = 4 if shape<3 else 2
    p[order[-need//(8-low):]] = low
    return p


def options(width,s):
    ids = ranked(width,s)
    return np.stack([np.full(len(width),8)]+[counts(idx,j) for idx in ids for j in range(4)])


def direct_route(z,t):
    q = z[t,0].astype(float)/8
    kv = z[:t+1,1:].astype(float)
    cut = (t//128-1)*128
    w = 2**(cut.bit_length()-1)
    kept,regions = [],[]
    probes = 0
    while w>=32:
        starts = [x+j for x in kept for j in (0,w)]
        if cut//w%2:
            starts.append((cut//w-1)*w)
        if len(starts)>4:
            probes += len(starts)
            scores = {x:kv[x:x+w,0].mean(0)@q for x in starts}
            kept = sorted(starts,key=lambda x:(-scores[x],x))[:4]
            regions.extend((x,w,scores[x]) for x in sorted(starts) if x not in kept)
        else:
            kept = starts
        w //= 2
    return q,kv,regions,probes


def raw_score(q,kv,regions,parts,check_swap=False):
    """Expand every scored subgroup. No parent identities or supplied means."""
    weight = np.exp(kv[:,0]@q)
    p = weight/weight.sum()
    target = p@kv[:,1]
    estimates = np.broadcast_to(weight,(len(parts),len(weight))).copy()
    differences = []
    for j,(x,n,_) in enumerate(regions):
        votes = {}
        for resolution in (2,4,8,16,32):
            keys = kv[x:x+n,0].reshape(resolution,-1,64).mean(1)
            v = np.repeat(np.exp(keys@q),n//resolution)
            estimates[parts[:,j]==resolution,x:x+n] = v
            if check_swap:
                votes[resolution] = np.r_[v.sum(),v@kv[x:x+n,1]]
        if check_swap:
            differences.append([votes[16]-votes[8],votes[4]-votes[8]])
    if check_swap:
        uniform = np.r_[estimates[0].sum(),estimates[0]@kv[:,1]]
        best = np.square(uniform[1:]/uniform[0]-target).sum()
        change = np.asarray(differences)
        c = len(change)
        donors = np.array(list(combinations(range(c),2)))
        delta = change[donors[:,0],1]+change[donors[:,1],1]
        for i in range(c):
            vals = uniform+change[i,0]+delta[(donors!=i).all(1)]
            actual = vals[:,1:]/vals[:,:1]
            best = min(best,np.square(actual-target).sum(1).min())
    estimates /= estimates.sum(1,keepdims=True)
    pred = estimates@kv[:,1]
    tv = .5*abs(estimates-p).sum(1)
    return pred,tv,np.square(pred-target).sum(1),best if check_swap else None


def check_samples(folder,seed,data):
    for test in (False,True):
        split = 'report' if test else 'validation'
        raw = np.load(folder/f'{split}-{seed}-qkv.npy',mmap_mode='r')
        for h in range(16):
            l,k = divmod(h,4)
            for j,start in enumerate((4096,5376,6656,8064)):
                i = 127 if test else 0
                q,kv,regions,probes = direct_route(raw[l,k],start+i)
                c = len(regions)
                x,w,s = np.array(regions).T
                if test:
                    close(w,data['widths'][h,j,i,:c])
                    close(s,data['scores'][h,j,i,:c])
                    close(data['layout'][h,j,i],[c,w.sum(),probes,len(kv)-w.sum()])
                    parts = data['choices'][h,j,i,:,:c]
                    z,tv,e,best = raw_score(q,kv,regions,parts,True)
                    close(z,data['answers'][h,j,i])
                    close(tv,data['tv'][h,j,i])
                    close(e[-2],best)
                else:
                    levels = options(w,s)
                    err = raw_score(q,kv,regions,levels)[2]
                    close(err,data['validation'][h,j,i])


def choices(data,seed,record,labels,errors):
    for h,v in enumerate(data['validation']):
        value = np.sum(v,axis=(0,1))
        fits = [int(value.argmin()),int(value[:9].argmin()),int(min([0,9,10,11,12],key=lambda k:value[k]))]
        for method,num in zip(('Tuned','Static','Shallow'),fits,strict=True):
            assert record['fitted'][method][h]==labels[num]
        for j,i in np.ndindex(4,128):
            c = int(data['layout'][h,j,i,0])
            width,scores = (data[k][h,j,i,:c] for k in ('widths','scores'))
            keep = data['choices'][h,j,i,:,:c]
            assert np.all(keep.sum(1)==8*c) and np.isin(keep,[2,4,8,16,32]).all()
            assert not data['choices'][h,j,i,:,c:].any()
            profiles = options(width,scores)
            err = data['profiles'][h,j,i]
            select = [0,*fits,labels.index('MassTilt')]
            np.testing.assert_array_equal(keep[:5],profiles[select])
            close(errors[h,j,i,:5],err[select])
            random = np.random.default_rng([208,seed,h,j,i]).permutation(keep[1])
            np.testing.assert_array_equal(random,keep[5])
            if fits[0]:
                q,shape = divmod(fits[0]-1,4)
                flip = counts(ranked(width,scores)[q][::-1],shape)
                np.testing.assert_array_equal(flip,keep[6])
            else:
                assert np.all(keep[6]==8)
            np.testing.assert_array_equal(keep[7],profiles[err.argmin()])
            close(errors[h,j,i,7],err.min())
            assert np.all(keep[8]==8) or ((keep[8]==16).sum()==1 and (keep[8]==4).sum()==2
                                          and (keep[8]==8).sum()==c-3)
            assert errors[h,j,i,8]<=err[0]+1e-10
            assert any(np.array_equal(keep[9],keep[k]) for k in (7,8))
            close(errors[h,j,i,9],min(errors[h,j,i,7:9]))


def verify(data,prior,seed,record,info):
    close(data['answers'][...,0,:],prior['answers'][...,1,:])
    close(data['tv'][...,0],prior['tv'][...,1])
    np.testing.assert_array_equal(data['layout'],prior['layout'])
    target = prior['targets']
    cheap = np.square(prior['answers'][...,0,:]-target).sum(-1)
    tail = np.zeros_like(cheap,dtype=bool)
    for h,j in np.ndindex(16,4):
        top = sorted(range(128),key=lambda i:-cheap[h,j,i])[:13]
        tail[h,j,top] = True
    errors = np.square(target[...,None,:]-data['answers']).sum(-1)
    norm = np.square(target).sum(-1)
    choices(data,seed,record,info['profiles'],errors)
    c,_,route,known = np.moveaxis(prior['layout'],-1,0)
    charged = 2*known+route+16*c
    scalar = 32*c+4*(65+3*np.log2(data['widths'].max(-1)/32))
    assert np.all(scalar<=64*c)
    work = record['work']
    assert work['charged']==charged.sum() and work['peak']==charged.max()
    assert work['gate_scalar_bound']==scalar.sum() and work['gate_scalar_cap']==64*c.sum()
    assert work['parents']==work['gate']==c.sum() and work['vector_only']==(charged-c).sum()
    assert work['summary_keys']==7*c.sum() and work['summary_values']==8*c.sum()
    assert work['swap_triples']==sum(int(n)*(int(n)-1)*(int(n)-2)//2 for n in c.ravel())
    assert work['route']==route.sum() and work['exact']==known.sum()
    print(seed,'work',work)
    print('method, overall, tail, ordinary, TV, p95, uniform rows')
    for j,key in enumerate(info['names']):
        result = record['results'][key]
        e = errors[...,j]
        for name,mask in [('rms',np.ones_like(tail)),('tail',tail),('ordinary',~tail)]:
            close(result[name],(e[mask].sum()/norm[mask].sum())**.5)
        close(result['p95'],np.quantile((e/norm)**.5,.95))
        close(result['tv'],data['tv'][...,j].mean())
        chosen = data['choices'][...,j,:]
        assert result['uniform']==((chosen==8).sum(-1)==c).sum()
        assert result['histogram']==[int((chosen==n).sum()) for n in (2,4,8,16,32)]
        print(key,*[round(result[m],6) for m in ('rms','tail','ordinary','tv','p95','uniform')])
    main,fixed,random,static,shallow = [record['results'][k] for k in ('Tuned','Time8','Random','Static','Shallow')]
    checks = dict(matched=True,overall=main['rms']/fixed['rms']<=.98,random=main['rms']/random['rms']<=.98,
                  tail=main['tail']/fixed['tail']<=.98,ordinary=main['ordinary']/fixed['ordinary']<=1.01)
    assert record['checks']==checks and record['passed']==all(checks.values())
    assert record['priority_gain']==(main['rms']/min(static['rms'],shallow['rms'])<=.99)
    print(seed,checks,record['priority_gain'],record['fitted'])


def main(out,source,credit):
    info = read(out/'verified.json')
    assert info==read(out/'scores.json') and digest(out/'setup.json')==info['setup']
    assert len(info['names'])==10 and len(info['profiles'])==21
    assert read(out/'setup.json')['credit']==digest(credit/'verified.json')
    for seed in (1461,1462):
        record = info['records'][str(seed)]
        path = out/f'{seed}.npz'
        assert digest(path)==record['sha']
        with np.load(path) as f:
            data = dict(f)
        with np.load(credit/f'{seed}.npz') as old:
            verify(data,dict(old),seed,record,info)
        check_samples(source/'pack',seed,data)
    passed = sum(v['passed'] for v in info['records'].values())
    assert info['decision']==['negative','inconclusive','success'][passed]
    assert info['priority_gain']==all(v['priority_gain'] for v in info['records'].values())
    print('audit passed',info['decision'],info['priority_gain'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
