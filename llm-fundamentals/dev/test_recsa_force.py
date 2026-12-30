"""F438. Judge boundary, signs and paired resampling."""
from recsa_force import judge,paired,np


def check(n=32,x=10,low=1,lead=80):
    gap = dict(Exact=dict(wins=n),vsSham=(x,low,20),vsScore=(10,2,20))
    return judge(gap,dict(Exact=dict(wins=lead),Score=dict(wins=100)))


if __name__=='__main__':
    assert check()=='success'
    assert check(n=31)=='negative'
    assert check(x=9)=='negative'
    assert check(low=0)=='inconclusive'
    assert check(lead=79)=='negative'
    x = dict(scores=np.tile(np.eye(2)[None],(10,1,1)))
    y = dict(scores=-x['scores'])
    assert paired(x,y)==[10]*3 and paired(y,x)==[-10]*3
    print('Passed F438 contrast and decision tests.')
