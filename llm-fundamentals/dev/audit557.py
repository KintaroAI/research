"""F557. Independently reconstruct ranking, timed costs, ratios and bytes on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from audit524 import archive,close
from audit545 import unit,logits
import recsa_liverank_data as data

MODES=('Original','Exact','Cached','Recomputed')
READERS=('Shared','Pointer')
METHODS=['Recent']+[m+'-'+r for m in MODES for r in READERS]
eq=np.testing.assert_array_equal


def verify_outputs(a,bank,details,ranker,original):
    x,parameters,mean,spread=a['features'],*ranker
    ref=bank['anchor']
    ids=a['ids']
    eq(ids,ref['lexical']['pool'][:,:16])
    eq(ids,ref['ids'])
    eq(a['v'],bank['v'])
    eq(x,ref['features'])
    learned=logits((x-mean)/spread,parameters)
    close(learned,a['scores'])
    close(learned,ref['scores'])
    q=unit(a['v'])
    keys=bank['key'][ids].astype(float)
    dots=(keys*q[:,None,:]).sum(2)
    exact=(unit(keys)*q[:,None,:]).sum(2)
    close(exact,a['cosine'])
    np.testing.assert_allclose(exact,x[:,:,0],rtol=1.e-6,atol=5.e-7)
    pick=np.lexsort((ids[:,1:],-dots[:,1:]),axis=1)[:,0]+1
    expected=np.c_[ids[:,0],ids[np.arange(len(ids)),pick]]
    eq(a['Original'],expected)
    slots=np.broadcast_to(np.arange(ids.shape[1]),ids.shape)
    for mode,score in [('Exact',exact),('Cached',learned),('Recomputed',learned)]:
        take=np.lexsort((slots,-score),axis=1)[:,:2]
        eq(a[mode],np.take_along_axis(ids,take,axis=1))
    for mode in MODES:
        method='Found' if mode in ('Cached','Recomputed') else mode
        eq(a[mode],ref['pairs'][method])
    for name in METHODS:
        label=name.replace('Cached','Found').replace('Recomputed','Found')
        target=ref['cost'][label]
        assert target.shape==a[name].shape==(3072,32)
        close(target,a[name])
        assert float(np.max(np.abs(target-a[name])))==details['deviation'][name]
    for r in READERS:
        eq(a['Cached-'+r],a['Recomputed-'+r])
    counts=details['size']
    assert counts['Original']==counts['Exact']==counts['Recomputed']
    for mode,t in counts.items():
        assert t['halves']==(2*49152*128*2 if mode=='Cached' else 0)
        assert t['fold']==t['text']==49152*128*2
        assert abs(t['postings']-original['storage'])<512
    return counts['Recomputed']['halves']==0


def audit_time(tag,rows,log,results):
    candidates={name:[] for name in METHODS}
    for i,round_ in enumerate(log['rounds']):
        assert round_['order']==METHODS[i:]+METHODS[:i]
        data=round_['data'][tag]
        assert set(data)==set(METHODS)
        for name,items in data.items():
            assert len(items)==2
            pieces=[]
            for (ix,raw,ref),entry in zip(rows,items,strict=True):
                assert entry['reader']>0
                for field in ('rank','search'):
                    assert entry[field]>=0 and (entry[field]==0)==(name=='Recent')
                label=name.replace('Cached','Found').replace('Recomputed','Found')
                base=raw[name][ix]
                costs=base.copy()
                positions=entry['changed']
                costs.ravel()[positions]=entry['values']
                eq(positions,np.flatnonzero(costs!=base))
                assert sha256(np.ascontiguousarray(costs)).hexdigest()==entry['forecast']
                close(costs,base)
                close(costs,ref['cost'][label][ix])
                values=np.array([entry[k] for k in ('search','rank','reader','total')])
                close(values[:3].sum(),values[-1])
                pieces.append(values)
            candidates[name].append(sum(pieces))
    times={k:np.array(a) for k,a in candidates.items()}
    for name,values in times.items():
        result=results[name]
        for i,field in enumerate(('search','rank','reader','total')):
            close(np.percentile(values[:,i],[0,50,100]),result[field])
        base='Pointer' if 'Pointer' in name else 'Shared'
        close(np.median(values[:,3]/times['Recent'][:,3]),result['over_recent'])
        for k in MODES:
            ratio=np.median(values[:,3]/times[k+'-'+base][:,3])
            close(ratio,result['ratio'][k])
    return bool(np.median(times['Recomputed-Shared'][:,3]/times['Exact-Shared'][:,3])<=1.25)


def main(out,root):
    torch.set_num_threads(1)
    config,paths=data.bind(root)
    setup=load(out/'setup.json')
    r=load(out/'verified.json')
    assert all(setup[k]==v for k,v in config.items())
    assert all(s['value']==0 for s in setup['observations'])
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert r['time_sha']==digest(out/'timings.json')
    timing=load(out/'timings.json')
    assert len(timing['rounds'])==9 and timing['uuid'].startswith('GPU-')
    assert digest(paths[550]/'timings.json')==load(paths[550]/'verified.json')['time_sha']
    memory=load(paths[550]/'timings.json')['writes']
    state,mean,sd=data.weights(paths)
    params={k:t.numpy().astype(float) for k,t in state.items()}
    assert r['work']==dict(extra_positions=dict(Cached=0,Recomputed=2048),base_batch=512,
      overhead=dict(parameters=sum(x.size for x in params.values()),normalizers=mean.size+sd.size),
      inputs=dict(candidates=16,raw_bytes=4096,fold_bytes=4096,half_bytes=8192))
    speed={}
    space=True
    for tag,seed in [('478',5461),('542',5501)]:
        rng=np.random.default_rng(seed)
        rows=[]
        for b,bank in enumerate(data.panel(paths,tag)):
            name=tag+str(b)
            ix=rng.choice(3072,64,replace=False)
            eq(bank['sample'],ix)
            raw=archive(out,r,name)
            space &= verify_outputs(raw,bank,r['details'][name],(params,mean,sd),
                                   memory[name]['cold']['native'])
            rows.append((ix,raw,bank['anchor']))
        speed[tag]=audit_time(tag,rows,timing,r['results'][tag])
        print('CPU verified both bank choices, forecasts, costs and times',tag,flush=True)
    assert speed==r['speed'] and space==r['space']
    assert r['decision']==('success' if space and all(speed.values()) else 'negative')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
