"""F572. Test strong and weak priors, no future access, position eligibility and decisions."""
import numpy as np
from recsa_vspans_score import apply,measures,describe,verdict,LIMITS,ARMS
from recsa_echo_index import compile_cpp
from audit569 import independent,near,eq


def tests():
    lib=compile_cpp()
    rng=np.random.default_rng(572)
    x=rng.integers(5000,size=(2,16640),dtype=np.uint16)
    x[0,16000:16024]=x[0,200:224]
    x[0,15997:16000]=x[0,197:200]
    x[1]=x[0]
    x[1,16024:]+=1
    y=rng.uniform(1,12,size=(2,512))
    y[1]=y[0]
    starts=np.array([16000]*2)
    r=apply(lib,x,starts,y,y.copy())
    for key in r:
        eq(r[key][0,:24],r[key][1,:24])
    assert r['Full'][0,0,2]==1 and r['Full'][1,24,2]==0
    assert r['Small'][0,0,0]==0 and r['Full'][0,20,0]==16
    full=np.pad(x[0],(530,0),constant_values=65535)
    eq(r['Full'][0],independent(full,16530,512,16384))
    mean=sum([1/1024,1/128,1/16,.25,.5])
    for arm,m in [('Copy',.01),('StrongCopy',.1)]:
        a=m*mean
        near(r[arm][0,0],-np.log2((1-a)*2**(-y[0,0])+a))
        assert (r[arm][0,:24]-y[0,:24]).sum()<-30
    table,_=describe(r,np.array([128,128]))
    assert sum(v['n'] for v in table['groups'].values())==256
    assert sum(v['per_id'] for v in table['groups'].values())==0
    rows={t:{k:np.ones(16) for k in ARMS} for t in ('Interrupted','Intact','Removed')}
    assert measures(rows)['decision']=='negative'
    rows['Interrupted']['Both']-=.05
    result=measures(rows)
    assert result['decision']==result['extra']=='success'
    near(result['ci']['specific'],[.05]*3)
    for key in LIMITS:
        ci=result['ci'].copy()
        ci[key]=[1.,-.01,1.]
        assert verdict(ci,LIMITS)=='inconclusive'
        ci[key]=[-1.,-1.,0.]
        assert verdict(ci,LIMITS)=='negative'
    print('F572 padded votes, protected timing, prices and decisions passed')


if __name__=='__main__':
    tests()
