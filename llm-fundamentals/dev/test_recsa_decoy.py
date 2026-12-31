"""F530. Validate center-only edits, no local match, ties, false reversals and paired gates."""
import numpy as np
import recsa_decoy_metrics as score
from recsa_decoy_route import inject
import test_recsa_transferage as earlier

eq = np.testing.assert_array_equal


def fixtures():
    earlier.fixtures()
    exact = np.array([.1,0.,.2,.2999])
    near = np.array([.1,-.52,.1,.2,.299899])
    eq(score.permission(exact,near,np.array([0,1,1,3,5])),[False,True,True,False])
    x = np.zeros((1,2,9000),dtype=int)
    x[0,:,8449:8451] = [[7,6],[2,6]]
    a,b = inject(x,np.array([8449]),np.array([2305]))
    eq(a[0,:,2305:2307],[[7,6],[2,6]])
    eq(b[0,:,2305:2307],[[2,6],[7,6]])
    eq(b[0,:,8449:8451],x[0,:,8449:8451])
    assert score.decision([10,1],[(9,10)])=='success'
    assert score.decision([9,1],[(10,10)])=='negative'
    assert score.decision([11,0],[(9,10)])=='inconclusive'
    assert score.decision([10,1],[(8,10)])=='negative'
    ids = np.arange(score.N)
    y = np.tile([34,78],(score.N,1))
    data = dict(tgt=y,copy=ids*8)
    for c in score.CASES:
        allow = np.ones(score.N,dtype=bool)
        if c in ('Conflict','Agree'):
            allow[:13] = False
        data[c+'_calls'] = score.actions(ids<300,allow)
        data[c+'_proposal'] = ids*8+(ids>=13)*16
        data[c+'_ends'] = data[c+'_borders'] = np.arange(score.N+1)
        data[c+'Group_address'] = np.column_stack([ids,ids,ids])
        data[c+'Group_work'] = ids
        for m in ('Age4','Group'):
            t = np.tile(np.eye(2),(score.N,1,1))
            first = y.copy()
            if m=='Group' and c=='Conflict':
                first[:13] = y[:13,::-1]
                t[:13] = -t[:13]
                t[12] = 0
            data[c+m+'_scores'] = t
            data[c+m+'_first'] = first
    r = score.summary(data)
    assert r['decision']=='success' and r['gain']['wins']['kept'][0]==13
    conflict = r['panels']['Conflict']
    assert conflict['Learned']['served']['reversed']==12
    assert conflict['Guard']['calls']==conflict['Exchanged']['calls']==287
    assert conflict['Guard']['served']['both']['lost']==0
    assert conflict['Learned']['agree']['both_to_foil']==13
    assert conflict['Learned']['agree']['first_to_wrong']==26
    assert conflict['Learned']['group_calls']==13 and not conflict['Guard']['group_calls']


if __name__=='__main__':
    fixtures()
    print('Matched copies, local tie handling, reversals, coverage, intervals and safety fixtures passed')
