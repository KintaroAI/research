"""F206 independent NumPy scoring, direct means, cost ledgers and stopping decisions."""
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


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)


def direct(z,t):
    """Separate raw-key route and raw-value scoring. No prefix tree or reader imports."""
    kv = z[:t+1,1:].astype(float)
    q = z[t,0].astype(float)/8
    cut = (t//128-1)*128
    width = 2**(cut.bit_length()-1)
    probes = 0
    retained,skipped = [],[]
    while width>=32:
        offsets = [pos+i for pos in retained for i in (0,width)]
        if cut//width%2:
            offsets.append((cut//width-1)*width)
        if len(offsets)>4:
            probes += len(offsets)
            offsets = sorted(offsets,key=lambda x:(-(kv[x:x+width,0].mean(0)@q),x))
        skipped.extend((x,width) for x in offsets[4:])
        retained = offsets[:4]
        width //= 2
    raw = np.exp(kv[:,0]@q)
    reference = raw/raw.sum()
    answer,variation = [],[]
    for parts in (4,8,16):
        weights = raw.copy()
        coarse = []
        for start,n in skipped:
            k = kv[start:start+n,0].reshape(parts,n//parts,64).mean(1)
            each = np.exp(k@q)
            weights[start:start+n] = np.repeat(each,n//parts)
            if parts==4:
                coarse.append(each*n/parts)
        if parts==4:
            values = np.concatenate(coarse)
            signal = [sum(abs(a-b) for a,b in values.reshape(-1,2))/weights.sum(),
                      values.sum()/weights.sum()]
        weights /= weights.sum()
        answer.append(weights@kv[:,1])
        variation.append(.5*abs(weights-reference).sum())
    return np.stack(answer),np.array(variation),signal,(len(skipped),sum(w for _,w in skipped),probes)


def group_list(c,d,exact):
    # Explicitly check the ledger at the earliest possible first slot.
    if exact:
        for first in range(0,128,4):
            if (first+1)*16*c-first*9*c>=5*c+2*d:
                return [(start,start+4,0 if start==first else 16) for start in range(first,128,4)]
    return [(start,min(start+4,128),16) for start in range(3,128,4)]


def predict(name,c,d,calibration,live,errors,seed):
    if name in ('Cheap','Time8','Fine'):
        return np.full(128,dict(Cheap=4,Time8=8,Fine=16)[name])
    result = np.full(128,4)
    rng = np.random.default_rng(seed)
    column = int(name=='Mass')
    quantiles = {n:np.percentile(calibration[:,column],100*((1/n) if name=='Reverse' else (1-1/n)))
                 for n in (2,3,4)}
    for start,end,resolution in group_list(c,d,name.startswith('Exact')):
        if name.endswith('Oracle'):
            k = 2 if resolution==16 else 3
            choose = min(range(start,end),key=lambda i:errors[i,k]-errors[i,0])
        elif name.endswith('Random'):
            choose = int(rng.choice(np.arange(start,end)))
        elif name=='Periodic':
            choose = start
        else:
            choose = end-1
            for i in range(start,end-1):
                x = live[i,column]
                limit = quantiles[end-i]
                if (x<=limit if name=='Reverse' else x>=limit):
                    choose = i
                    break
        result[choose] = resolution
    return result


def check_stream(folder,seed,z,info):
    raw = np.load(folder/f'report-{seed}-qkv.npy',mmap_mode='r')
    calibration = np.load(folder/f'validation-{seed}-qkv.npy',mmap_mode='r')
    assert z['answers'].shape==(16,4,128,4,64)
    delta = ((z['answers']-z['targets'][...,None,:])**2).sum(-1)
    for h in range(16):
        l,k = divmod(h,4)
        x = raw[l,k].astype(float)
        for j,start in enumerate(info['windows']):
            positions = np.arange(start,start+128)
            matrix = x[positions,0]@x[:,1].T/8
            matrix[positions[:,None]<np.arange(8192)] = -np.inf
            votes = np.exp(matrix-matrix.max(1,keepdims=True))
            dense = (votes/votes.sum(1,keepdims=True))@x[:,2]
            close(dense,z['targets'][h,j])
            close(dense,z['answers'][h,j,:,3])
            assert z['tv'][h,j,:,3].max()<1e-10
            for i in (0,127):
                ans,tv,signal,geom = direct(x,start+i)
                c,d,p = geom
                close(ans,z['answers'][h,j,i,:3])
                close(tv,z['tv'][h,j,i,:3])
                close(signal,z['signals'][h,j,i])
                before = direct(calibration[l,k],start+i)[2]
                close(before,z['validation'][h,128*j+i])
            layout = np.stack([np.full(128,v) for v in geom]+[positions+1-d],axis=1)
            np.testing.assert_array_equal(layout,z['layout'][h,j])
            for m,name in enumerate(info['names']):
                expect = predict(name,c,d,z['validation'][h],z['signals'][h,j],
                                 delta[h,j],[206,seed,l,k,j])
                np.testing.assert_array_equal(expect,z['choices'][h,j,:,m])
    return delta


def score(data,errors,record,names):
    norm = np.square(data['targets']).sum(-1)
    tail = np.zeros_like(norm,dtype=bool)
    for h,j in np.ndindex(16,4):
        ids = sorted(range(128),key=lambda i:-errors[h,j,i,0])[:13]
        tail[h,j,ids] = True
    assert record['tail']==int(tail.sum())==832 and record['rows']==norm.size==8192
    c,d,probes,known = np.moveaxis(data['layout'],-1,0)
    fixed = probes+known*2+c*16
    for m,name in enumerate(names):
        choice = data['choices'][...,m]
        r = record['results'][name]
        active = name not in ('Cheap','Time8','Fine')
        actual = np.zeros_like(norm)
        tv = np.zeros_like(norm)
        for k,v in enumerate((4,8,16,0)):
            select = choice==v
            actual[select] = errors[...,k][select]
            tv[select] = data['tv'][...,k][select]
        for key,group in [('rms',np.ones_like(tail)),('tail',tail),('ordinary',~tail)]:
            close(r[key],(actual[group].sum()/norm[group].sum())**.5)
        close(r['tv'],tv.mean())
        close(r['p95'],np.quantile((actual/norm)**.5,.95))
        extra = (np.where(choice==16,37*c,np.where(choice==0,5*c+2*d,9*c))
                 if active else choice*c*2)
        work = probes+2*known+extra
        balance = np.add.accumulate(fixed-work,axis=2)
        assert balance.min()==r['bank_min'] and balance.max()==r['bank_max']
        if active:
            assert balance.min()>=0
            if not name.startswith('Exact'):
                assert np.all(balance[:,:,-1]==0)
        assert balance[:,:,-1].sum()==r['remainder']
        assert work.sum()==r['total'] and work.max()==r['peak']
        close(work[tail].mean(),r['tail_mean'])
        close(work[~tail].mean(),r['ordinary_mean'])
        high = (choice==0)|(choice==16)
        assert high.sum()==r['high'] and high[tail].sum()==r['tail_high']
        assert (choice==0).sum()==r['dense'] and (choice[tail]==0).sum()==r['tail_dense']
        values = known+np.where(choice==0,d,c*choice)
        wasted = c*4*high*int(active)
        keys = probes+values+wasted
        for key,expected in [('keys',keys),('values',values),('route',probes),('gate',c*int(active)),
                             ('discarded',wasted),('coarse',4*c*int(active)),('common_exact',known),
                             ('units',work)]:
            close(expected.mean(),r['mean'][key])
        print(name,*[round(r[k],6) for k in ('rms','tail','ordinary','tv','p95','tail_high','dense',
                                              'tail_dense','total','peak','remainder')])
    table = record['results']
    main,fixed,rand = [table[k] for k in ('Disagree','Time8','Random')]
    checks = dict(matched=main['total']==fixed['total']==rand['total'] and main['bank_min']>=0,
                  overall=main['rms']/fixed['rms']<=.98,random=main['rms']/rand['rms']<=.98,
                  tail=main['tail']/fixed['tail']<=.95,ordinary=main['ordinary']/fixed['ordinary']<=1.02)
    assert record['checks']==checks and record['passed']==all(checks.values())


def main(folder,source):
    info = read(folder/'verified.json')
    assert info==read(folder/'scores.json') and info['setup']==digest(folder/'setup.json')
    assert info['levels']==[4,8,16,0] and info['windows']==[4096,5376,6656,8064]
    assert info['prefix_bytes_per_head']==16777216 and info['merges_per_head']==8191
    assert len(info['names'])==12
    for seed in (1461,1462):
        record = info['records'][str(seed)]
        path = folder/f'{seed}.npz'
        assert record['sha']==digest(path)
        with np.load(path) as raw:
            data = dict(raw)
        errors = check_stream(source/'pack',seed,data,info)
        print(seed,'rms, tail, ordinary, TV, p95, tail upgrades, dense, tail dense, units, peak, spare')
        score(data,errors,record,info['names'])
    passes = sum(r['passed'] for r in info['records'].values())
    assert info['decision']==['negative','inconclusive','success'][passes]
    print('audit passed',info['decision'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
