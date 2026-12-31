"""F494. Fixed tests for paired and conditional decisions."""
import numpy as np
import recsa_requests as task


def fixtures():
    lead = dict(Free=dict(pairs=200),Relay=dict(pairs=180))
    gap = dict(Relay=dict(both=96,pairs=75),gains=dict(Free=[30,1,40]))
    price = dict(Relay=dict(overall=[0,0,.001],names=[0,0,.049]))
    case = lambda: task.verdict(lead,gap,[5,1,9],price)['joint']
    assert case()=='success'
    price['Relay']['names'][2] = .05
    assert case()=='inconclusive'
    price['Relay']['names'][0] = .05
    assert case()=='negative'
    price['Relay']['names'] = [0,0,0]
    gap['gains']['Free'][1] = 0
    assert case()=='inconclusive'
    gap['Relay']['both'] = 95
    assert case()=='negative'
    mask = np.array([[True,False],[True,True]])
    a = task.conditional(np.array([[2.,-1.],[0.,1.]]),mask)
    assert a==[1.,.5,2.] and task.paired(np.array([1.,-1.]))==[0,-2,2]
    data = dict(cue=np.array([17]),tgt=np.array([[2,3]]))
    for k in task.PAIRED:
        data[k+'scores'] = np.array([[[0.,-1.],[-1.,0.]]])
        data[k+'where'] = np.array([[16,23]])
        data[k+'first'] = np.array([[2,5]])
    row,_ = task.report(data)
    assert row['Relay']==dict(pairs=1,both=1,right=2,first=1)


if __name__=='__main__':
    fixtures()
    print('F494 intervals, first choices, paired counts, safety and joint decisions passed.')
