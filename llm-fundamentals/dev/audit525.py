"""F525. Reconstruct the training sample, both cuts and deployed calls on CPU."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest,stream

eq=np.testing.assert_array_equal


def audit_sources(out,data):
    cfg=load(out/'setup.json')
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    assert cfg['spec_sha256']==digest(HERE.parent/'tasks/00513-recsa-call.json')
    record=load(out/'verified.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    assert record['raw']==digest(out/'outputs.npz')
    for file,h in record['fit'].items():
        assert digest(out/file)==h
    raw=dict(np.load(out/'outputs.npz'))
    w=np.load(out/'training.npy')
    assert w.shape==(4096,2) and np.isfinite(w).all()
    pairs=np.load(data/'exp_00441/001_locate/pairs.npz')['pairs']
    i=131072
    t=np.random.default_rng(5251)
    random=t.integers(330000032,348000000,size=7*i+4096)
    eq(raw['rows'],np.concatenate([pairs[:i,1],random[:7*i],pairs[i:,1],random[7*i:]]))
    eq(raw['order'][:,:32].flatten(),t.permutation(i))
    eq(raw['order'][:,32:].flatten(),i+t.permutation(7*i))
    assert (raw['validation'][1,0]>raw['validation'][1,1]).mean()>=.6
    ref=data/'exp_00521/001_trigger'
    assert digest(ref/'verified.json')==cfg['files']['521']
    assert digest(ref/'outputs.npz')==load(ref/'verified.json')['raw']
    with np.load(ref/'outputs.npz') as source:
        for k in ('target','tgt','flag','work','absent'):
            eq(raw[k],source[k])
        for c in ('Gap','Lead','ordinary'):
            blob=source[c]
            for j in range(0,len(blob),8):
                s=slice(j,j+8)
                z=(blob[s].view('u2').astype('u4')<<16).view('f4').astype('f8')
                h=np.exp(z-z.max(-1,keepdims=True))
                p=h/h.sum(-1,keepdims=True)
                eq(raw[c+'_first'][s],z.argmax(-1))
                np.testing.assert_allclose(raw[c+'_mass'][s],p[:,:,0,raw['flag']].sum(-1),rtol=0,atol=1e-12)
                t=raw['target'][s,:,None,None] if c=='ordinary' else raw['tgt'][s,None,None,:]
                scores=np.log2(np.take_along_axis(p,t,-1)).reshape(*p.shape[:2],-1)
                np.testing.assert_allclose(scores,raw[c+'_log'][s],rtol=0,atol=1.e-11)
    return raw,record


def main(out,data):
    d,r=audit_sources(out,data)
    panels=['Lead','Gap','ordinary']
    v=r['policies']
    for rule in ('mass','learned'):
        a=np.sort(d['cal_'+rule].flatten())
        p=.87*(len(a)-1)
        assert abs(r[rule]-np.interp(p,np.arange(len(a)),a))<1e-12
    sample=np.random.default_rng(5211).integers(120,size=(5000,120))
    results={}
    for method in ('Switch','Mass','Learned','Displaced'):
        policies=v[method]
        for c in panels:
            row=policies[c]
            if method=='Displaced':
                m=d[c+'_learned']
                ix=(np.arange(len(m))+len(m)//2)%len(m)
                call=m[ix]>r['learned']
            elif method=='Switch':
                call=d[c+'_mass']>=.10
            else:
                call=d[c+'_'+method.lower()]>r[method.lower()]
            assert row['calls']==call.sum()
            x=d[c+'_log']
            first=d[c+'_first']
            pred=np.where(call,first[:,:,1],first[:,:,0])
            if c=='ordinary':
                assert (pred==d['target']).sum()==row['correct']
                assert d['work'][call].sum()==row['work']
                delta=x[:,:,0]-np.where(call,x[:,:,1],x[:,:,0])
                assert (delta>2).sum()==row['tail']
                for k,mask in [('overall',np.ones_like(call)),('names',d['flag'][d['target']]),('absent',d['absent'])]:
                    sums=np.where(mask,delta,0.).sum(1)
                    estimates=sums[sample].sum(1)/mask.sum(1)[sample].sum(1)
                    np.testing.assert_allclose([delta[mask].mean(),*np.percentile(estimates,[2.5,97.5])],row[k])
                continue
            ref=int(c=='Gap')
            y=np.where(call[:,:,None],x[:,:,2:4],x[:,:,:2])
            gold=(x[:,0,2*ref]>x[:,0,2*ref+1])&(x[:,1,2*ref]<x[:,1,2*ref+1])
            ok=(y[:,0,0]>y[:,0,1])&(y[:,1,0]<y[:,1,1])
            results[method,c]=ok.astype(int)
            both=(pred==d['tgt']).all(1)
            assert ok.sum()==row['pairs'] and (ok&gold).sum()==row['kept']
            assert (pred==d['tgt']).sum()==row['first'] and both.sum()==row['both']
            assert (both&(first[:,:,ref]==d['tgt']).all(1)).sum()==row['kept_both']
        a,b,z=[policies[k] for k in panels]
        ok=a['kept']>=266 and a['kept_both']>=139 and b['kept']>=80 and b['kept_both']>=28
        ok=ok and z['calls']<=2304 and z['overall'][0]<=.002 and z['names'][0]<=.05
        sure=z['overall'][2]<=.002 and z['names'][2]<=.05
        assert policies['decision']==(('success' if sure else 'inconclusive') if ok else 'negative')
    delta=results['Learned','Gap']-results['Mass','Gap']
    gain=np.random.default_rng(5252).choice(delta,(5000,384)).sum(1)
    np.testing.assert_allclose(r['gain'],[delta.sum(),*np.percentile(gain,[2.5,97.5])])
    ok=delta.sum()>=5 and results['Learned','Lead'].sum()+5>=results['Mass','Lead'].sum()
    ok=ok and v['Learned']['ordinary']['calls']-v['Mass']['ordinary']['calls']<=307
    assert r['comparison']==(('success' if np.percentile(gain,2.5)>0 else 'inconclusive') if ok else 'negative')
    assert r['decision']==v['Learned']['decision']
    print('Training stream, forecasts, calibration, calls and both decisions reproduced.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
