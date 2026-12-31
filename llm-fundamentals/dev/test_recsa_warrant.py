"""F574. Prior, reset and paired-decision fixtures."""
import numpy as np
from recsa_warrant_data import RULES,TRIPLE,TEXTS,forecasts
from recsa_warrant_score import summary,measures,decision
from recsa_echo_index import compile_cpp
from audit569 import eq,near


def tests():
    lib=compile_cpp()
    data={k:np.ones((64,512))*2 for k in ('Local512','Local','History')}
    alt=data['History']
    alt[:,::2]+=.001
    for i in range(64):
        j=i*7
        alt[i,j:j+32]=1.
    e=np.zeros((64,512,8),dtype='u2')
    r=forecasts(lib,data,e,e,{})
    for name,(p,clock) in RULES.items():
        a,b=[r[k].reshape(-1,clock).cumsum(1) for k in ('Anchor','Both')]
        z=-np.logaddexp2(np.log2(1-p)-a,np.log2(p)-b)
        near(r[name].reshape(-1,clock).cumsum(1),z)
    near(r['Weight'][:,0],.05)
    assert r['Weight'][np.arange(64),np.arange(64)*7+31].min()>.99
    assert (r['Guard']-r['Anchor']).cumsum(1).max()<-np.log2(.95)+1.e-8
    data['History'][-1,256:]=10.
    changed=forecasts(lib,data,e,e,{})
    eq(r['Weight'][-1,:257],changed['Weight'][-1,:257])
    eq(r['Guard'][:-1],changed['Guard'][:-1])
    rows={}
    for k in TRIPLE+TEXTS:
        _,rows[k]=summary(k,r,np.full(64,512))
        if k!='Interrupted':
            for key in list(rows[k])+['Carry','Displaced','Adjacent']:
                rows[k][key]=np.full(64,2.)
    a=rows['Interrupted']
    a['Copy']=a['GuardCopy']=np.full(64,2.)
    a['Both']=a['Guard']=np.full(64,1.)
    out=measures(rows)
    assert out['cases']['Guard']['decision']=='success'
    assert out['controls']==dict(Stories='negative',Plays='negative')
    rows['Removed']['Guard']-=1
    assert measures(rows)['cases']['Guard']['decision']=='negative'
    for v in [0.,-.002,-.00015]:
        assert decision([([v,v,1],v)])=='success'
        assert decision([([v,v-.1,1],v)])=='inconclusive'
        assert decision([([v-.1,v-.1,1],v)])=='negative'
    print('F574 posterior, clocks, prior, cap and decision controls passed')


if __name__=='__main__':
    tests()
