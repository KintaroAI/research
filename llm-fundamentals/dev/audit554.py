"""F554. Reconstruct prompts, dense token prices, causal mixture and bootstrap on CPU."""
from pathlib import Path
import sys
import hashlib
import numpy as np
from audit257 import load,digest

eq=np.testing.assert_array_equal


def recover(a,b,n):
    cumulative=np.stack([np.cumsum(v.reshape(-1,n),axis=1) for v in (a,b)])
    total=1-np.logaddexp2(-cumulative[0],-cumulative[1])
    bound=float((total[:,-1]-cumulative[:,:,-1].min(0)).max())
    assert bound<1+1e-10
    return np.diff(total,axis=1,prepend=0.).reshape(a.shape),bound


def audit(out,root):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    old=root/'exp_00543/001_continuous'
    panel=np.load(old/'panel.npz')
    totals={}
    for tag,hashval in r['files'].items():
        path=out/(tag+'.npz')
        assert digest(path)==hashval
        f=dict(np.load(path))
        ref=np.load(old/(tag+'-scores.npz'))
        eq(f['Age4'],ref['loss'][:,0])
        eq(f['Protected'],ref['loss'][:,4])
        eq(f['work'],ref['work'][:,::32])
        eq(f['address'],ref['at'][:,1,::32])
        rows=panel[tag][128:]
        end=panel['source'][128:,1]
        summary=r['summary'][tag]
        assert summary['scores']==int(f['work'].sum())
        results={}
        for name,val in summary['means'].items():
            if name.startswith(('Carry','Reset')):
                width=128 if name.startswith('Carry') else 32
                value,bound=recover(f['Local512'],f[name[5:]],width)
                np.testing.assert_allclose(bound,summary['excess'][name],atol=1e-10)
            elif name in ('Age4','Protected'):
                value=f[name]
            else:
                h=hashlib.sha256()
                for i,row in enumerate(rows):
                    for j in range(4):
                        pos=16257+32*j
                        if name.startswith('Local'):
                            seq=row[pos-int(name[5:]):pos+32]
                        elif name=='Adjacent':
                            seq=row[pos-160:pos+32]
                        else:
                            a=max(0,min(15616,int(f['address'][i,j])//8*8-60))
                            if name=='Far':
                                a=(a+7808)%15617
                            if name=='Supplied':
                                assert tag=='Interrupted'
                                a=max(0,int(end[i])-128)
                            assert a+128<=15744
                            seq=np.r_[row[a:a+128],row[pos-32:pos+32]]
                        eq(seq[-32:],row[pos:pos+32])
                        h.update(seq.tobytes())
                assert h.hexdigest()==str(f[name+'_sequence'])
                value=(f[name+'_norm']-f[name+'_target'].astype(float))*np.log2(np.e)
            np.testing.assert_allclose(value,f[name],rtol=0,atol=5e-11)
            np.testing.assert_allclose(value.mean(),val,rtol=0,atol=5e-12)
            results[name]=value.mean(1)
        assert np.count_nonzero(results['CarryTree']>results['Local512'])==summary['harmed']
        totals[tag]=results
        print('CPU reconstructed prompts, issued prices and bounds',tag,flush=True)
    rng=np.random.default_rng(5541)
    idx=rng.integers(0,2048,(5000,2048),dtype='i4')
    for base in ('Protected','Local512'):
        g=totals['Interrupted']
        d={k:y[base]-y['CarryTree'] for k,y in totals.items()}
        values=dict(gain=d['Interrupted'],Removed=d['Removed'],Intact=d['Intact'])
        if base=='Local512':
            values.update(specific=d['Interrupted']-d['Removed'],adjacent=g['CarryAdjacent']-g['CarryTree'],
                          far=g['CarryFar']-g['CarryTree'])
        good=limits=True
        for key,x in values.items():
            l,h=np.percentile(x[idx].mean(1),[2.5,97.5])
            np.testing.assert_allclose(r['ci'][base][key],[x.mean(),l,h],atol=1e-11,rtol=0)
            if key in ('Removed','Intact'):
                good &= x.mean()>=-.005
                limits &= l>=-.005
            else:
                good &= x.mean()>=(.020 if key=='gain' else .010)
                limits &= l>0
        assert r['outcomes'][base]==('negative' if not good else 'success' if limits else 'inconclusive')
    assert r['decision']==r['outcomes']['Local512']
    assert r['work']==dict(inputs=4*(512+31+160+31),projections=4*64,queries=4)
    print('CPU checks passed on paired histories, bounds and workload.')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
