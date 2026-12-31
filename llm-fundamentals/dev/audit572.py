"""F572. Independent occurrence sorting and joint likelihoods per stream and band."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit569 import independent,near,eq

VIEWS=('Interrupted','Removed','Intact')


def verify_prices(base,cost,stats,zero):
    """Recalculate several streams at once in log space using joint evidence."""
    for i in range(0,len(base),128):
        a=np.array([0.,1/1024,1/128,1/16,1/4,1/2])
        prior=np.log2([zero]+[(1-zero)/5]*5)
        e=stats[i:i+128]
        y=base[i:i+128]
        q=e[:,:,2]/np.maximum(1,e[:,:,1])
        x=np.log2(1-a+(q*np.exp2(y))[:,:,None]*a)
        z=np.zeros(y.shape)
        for lo,hi in [(2,2),(3,3),(4,7),(8,16)]:
            mask=(e[:,:,0]>=lo)&(e[:,:,0]<=hi)
            z+=np.logaddexp2.reduce(prior+(x*mask[:,:,None]).cumsum(axis=1),axis=2)
        near(y-np.diff(z,axis=1,prepend=0),cost[i:i+128])
        assert z.min()>=4*np.log2(zero)-1.e-7


def audit(out,root):
    cfg=load(out/'verified.json')
    assert cfg==load(out/'scores.json') and cfg['setup']==digest(out/'setup.json')
    bank=root/'exp_00558/001_protected'
    clock=root/'exp_00564/001_phase'
    suffix=np.memmap(root/'exp_00257/001_corpus/train.bin',dtype='<u2',mode='r',offset=2*374000000,
                     shape=(2176,128))[128:]
    values={}
    for tag in VIEWS:
        path=out/(tag+'.npz')
        assert cfg['files'][tag]==digest(path)
        r=dict(np.load(path))
        with np.load(bank/'panel.npz') as f:
            text=np.hstack([np.full((2048,530),65535,'u2'),f[tag][128:],suffix])
        with np.load(clock/(tag+'.npz')) as f:
            end=f['end']
            for k in ('Local','History'):
                eq(r[k].ravel(),f[k].ravel())
            words=f['target']
        for name,h in [('Full',16384),('Small',512)]:
            for i,row in enumerate(text):
                start=16915-end[i]
                eq(row[start:start+512],words[i])
                eq(r[name][i],independent(row,start,512,h))
        for k,model in [('Near','Local'),('Copy','Local'),('Both','History'),
                        ('StrongCopy','Local'),('StrongBoth','History')]:
            verify_prices(r[model],r[k],r['Small' if k=='Near' else 'Full'],
                          .5 if k.startswith('Strong') else .95)
        def cut(v):
            return np.stack([x[j-128:j] for x,j in zip(v,end)])
        tab=cfg['table'][tag]
        means=values[tag]={}
        for k,cost in tab['ending'].items():
            means[k]=cut(r[k]).mean(1)
            near(means[k].mean(),cost)
            near(r[k].mean(),tab['stream'][k])
        event=cut(r['Full'])
        g=cut(r['Local']-r['History'])
        labels=np.where(event[:,:,2]>0,2,np.sign(event[:,:,1]))
        for j,k in enumerate(['absent','miss','hit']):
            item=tab['groups'][k]
            v=g[labels==j]
            assert item['n']==len(v)
            near([item['average'],item['per_id']],[v.mean(),v.sum()/g.size])
        print('Checked positions and mixtures',tag,flush=True)
    a,b,c=[values[t] for t in VIEWS]
    g=a['Copy']-a['Both']
    u=b['Copy']-b['Both']
    dist=dict(gain=g,specific=g-u,intact=c['Copy']-c['Both'],removed=u,
              strong=a['StrongCopy']-a['StrongBoth'],echo=a['History']-a['Both'],
              long=a['Near']-a['Copy'],raw=a['Local']-a['Copy'],original=a['Local']-a['History'])
    idx=np.random.default_rng(5721).integers(2048,size=(5000,2048),dtype='i4')
    for k,y in dist.items():
        near(cfg['ci'][k],[y.mean(),*np.quantile(y[idx].mean(1),[.025,.975])],1.e-10)
    for name,limits in [('decision',dict(gain=.02,specific=.02,removed=-.005,intact=-.005)),
                        ('extra',dict(echo=.001))]:
        ok=all(dist[k].mean()>=m for k,m in limits.items())
        sure=all(cfg['ci'][k][1]>=m if m<0 else cfg['ci'][k][1]>0 for k,m in limits.items())
        assert cfg[name]==('negative' if not ok else 'success' if sure else 'inconclusive')
    print('F572 intervals and decisions passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
