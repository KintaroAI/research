"""F575. Changing unrevealed words or skipped reads cannot trigger a call."""
import numpy as np
from recsa_defer_data import NAMES,release,issue
from recsa_defer_score import score,classify,TRIPLE
from audit569 import eq


def tests():
    a=np.ones((64,512))
    b=a.copy()
    b[:,32:64]+=.125
    allowed=np.ones((64,16),bool)
    calls=release(a,b,allowed)
    for k in ('Two','Positive','Four'):
        eq(calls[k],np.broadcast_to(np.arange(16)>=2,(64,16)))
    eq(calls['Tail'].sum(1),2)
    rng=np.random.default_rng(575)
    future=b.copy()
    for j in range(16):
        future[:]=b
        future[:,32*j:]=rng.uniform(1,12,size=(64,512-32*j))
        other=release(a,future,allowed)
        for k in calls:
            eq(calls[k][:,:j+1],other[k][:,:j+1])
    x=a.reshape(-1,128)
    bad=x.copy()
    for k in calls:
        use=calls[k].reshape(-1,4)
        y=issue(x,x,bad,use)
        changed=bad.copy()
        changed.reshape(-1,32)[~use.ravel()]=np.nan
        eq(y,issue(x,x,changed,use))
    rows={}
    for tag in TRIPLE+('Stories','Plays'):
        v=rows[tag]={'Anchor':np.ones(64)}
        for k in NAMES:
            v[k]=np.ones(64)
            v[k+'Calls']=np.full(64,12 if k=='Original' else 1)
    for k in ('Original','Four'):
        rows['Interrupted'][k]*=.90
    cases=score(rows)
    assert cases['Four']['decision']==cases['Four']['strict']=='success'
    assert cases['Original']['decision']==cases['Never']['strict']=='negative'
    assert classify([[.02,-.01,.03]])=='inconclusive'
    print('F575 decision, future, eligibility and skipped-read controls passed')


if __name__=='__main__':
    tests()
