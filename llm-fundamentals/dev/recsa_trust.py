"""F448. Combine predictions in probability space. No answer IDs enter the rule."""
import numpy as np

ARMS = ('Recent','Copy','Equal','WrongEqual','Choose','Soft','Shift')


def mix(a,b,bits):
    z = np.expand_dims(bits,axis=-1)
    return np.logaddexp2(a,b+z)-np.logaddexp2(0.,z)


def merge(cost,scores):
    r,c,w = (scores[k] for k in ['Recent','Copy','Wrong'])
    saved = (cost['Recent']-cost['Copy']).sum(-1)
    assert np.isfinite(saved).all()
    forecasts = dict(Recent=r,Copy=c,Equal=mix(r,c,0.),WrongEqual=mix(r,w,0.),
                     Choose=np.where(saved[...,None]>0,c,r),Soft=mix(r,c,saved),
                     Shift=mix(r,c,np.roll(saved,len(r)//2,axis=0)))
    assert all(np.isfinite(x).all() for x in forecasts.values())
    return forecasts,saved


def judge(records):
    outcomes = {}
    for arm in ['Soft','Equal','Choose']:
        near = records['Lead4096']['delta'][arm]
        far = records['Gap4096']['delta'][arm]
        ok = near[0]>=10 and far[0]>=10
        for label in ('Lead4096','Lead16384','Gap4096','Gap16384'):
            ref = 'Recent' if label.startswith('Lead') else 'Copy'
            wins = records[label]['wins']
            ok &= 10*wins[arm]>=9*wins[ref]
        outcomes[arm] = 'negative' if not ok else 'success' if min(near[1],far[1])>0 else 'inconclusive'
    effects = list(records['combined4096'].values())
    outcomes['adaptive'] = ('negative' if min(v[0] for v in effects)<5 else
                            'success' if min(v[1] for v in effects)>0 else 'inconclusive')
    return outcomes


def examples():
    a,b = np.log2([[.3,.1,.6],[.6,.2,.2]])
    for z,w in [(-1000,0.),(1000,1.),(0.,.5),(1.,2/3)]:
        np.testing.assert_allclose(np.exp2(mix(a,b,z)),a*0+(1-w)*np.exp2(a)+w*np.exp2(b))
    part = dict(wins=dict(Recent=80,Copy=80,Soft=72,Equal=71,Choose=80),
                delta=dict(Soft=[10,1],Equal=[9,1],Choose=[10,0]))
    probe = {partname+size:part for partname in ['Lead','Gap'] for size in ['4096','16384']}
    probe['combined4096'] = dict(Equal=[5,1],Shift=[6,1])
    assert judge(probe)==dict(Soft='success',Equal='negative',Choose='inconclusive',adaptive='success')
