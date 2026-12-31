"""F581. Timing, suffix changes, eligibility and threshold fixtures."""
import numpy as np
from recsa_alarm_data import schedules,issue
from recsa_alarm_score import outcome
from audit569 import eq


def tests():
    r={k:np.full((4,128),3.) for k in ('Local','Local512','Local96','Tree')}
    r.update(V512=np.ones((4,32)),V96=np.ones((4,32)),
             History_calls=np.ones((4,4),bool),FullVotes=np.zeros((1,512,8),'u2'))
    r['Local96'][0,0]=11.
    r['Local96'][0,30:32]=1.
    r['V512'][0,-1]=5.
    r['FullVotes'][0,63,[0,1,2,5]]=[3,2,1,2]
    r['Local'][0,63]=r['Local512'][0,63]=8.
    again=schedules(r)
    assert again['Suffix'][0,1] and again['Suffix'][0,0]
    assert not again['FullBlock'][0,1] and again['FullBlock'][0,0]
    assert again['Match'][0,2] and again['Match'].sum()==1
    damaged=r['FullVotes'].copy()
    damaged[0,63,5]=1
    assert not schedules(r|{'FullVotes':damaged})['Match'].any()
    for j in range(16):
        bad={k:x.copy() for k,x in r.items()}
        bad['FullVotes'][:,32*j:]=1
        bad['Local512'].ravel()[32*j:]=19
        later=schedules(bad)
        for k,x in again.items():
            eq(x[:,:j+1],later[k][:,:j+1])
    for use in again.values():
        altered=r['Tree'].copy()
        altered.reshape(-1,32)[~use.ravel()]=np.nan
        def view(x):
            return issue(r['Local'],r['Local96'],x,use.reshape(-1,4))
        eq(view(altered),view(r['Tree']))
    ci={k:np.ones(3) for k in ('gain','specific','margin','reference','extra','intact','budget')}
    assert outcome(ci)=='success'
    for k in ('gain','specific','extra','margin','budget','intact'):
        assert outcome(ci|{k:[1.,-1.,2.]})=='inconclusive'
        assert outcome(ci|{k:[-1.,-1.,2.]})=='negative'
    print('F581 eligibility, suffix, causal cuts, damage and decision controls passed')


if __name__=='__main__':
    tests()
