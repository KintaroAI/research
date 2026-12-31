"""F585. Boundary actions and costs when no requests are made."""
import numpy as np
from recsa_changeclock_path import capacity,alarm
from recsa_changeclock_data import summarize,classify


def tests():
    assert [capacity(n,32) for n in (0,1,32,33)]==[0,32,32,64]
    assert classify(dict(Intact=.95,Interrupted=1.02))=='success'
    assert classify(dict(Intact=.9501,Interrupted=1.02))=='negative'
    assert classify(dict(Intact=.90,Interrupted=1.021))=='negative'
    z = np.zeros((4,128))
    r = dict(Local=z,Local96=z,Local32=z,Local512=z,V96=z[:,:32].copy(),V512=z[:,:32])
    fit = dict(cuts=[0.,0.],mean=np.zeros(102),sd=np.ones(102),b=np.zeros(103))
    assert alarm('Original',r,fit).all() and not alarm('Detect',r,fit).any()
    assert not alarm('Peak',r,fit).any() and not alarm('Never',r,fit).any()
    r['V96'][2,4] = 4.
    assert alarm('Original',r,fit).sum()==12
    v = dict(common=[1.,1.,1.])
    for i,k in enumerate(('Original','Peak','Detect','Never')):
        v[k] = dict(seconds=[1.-i/4]*5,capacity=[0,0,0])
    doc = summarize(dict(timing={t:dict(rounds=[v]*8) for t in ('Intact','Interrupted')}))
    assert doc['decision']==doc['peak']=='success'
    assert doc['table']['Intact']['Detect']['ratio']==[5.5/8]*3


if __name__=='__main__':
    tests()
