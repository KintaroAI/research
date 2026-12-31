"""F566. Edge conditions on saturated, mixed and sparse clues and both cohorts."""
import numpy as np

import audit566_search as check
import audit566_stats as audit
import recsa_spread_search as search
import recsa_spread_stats as stats
from recsa_doublebank_search import Index

eq = np.testing.assert_array_equal


def tests():
    cost = search.quota
    for width in (16,32):
        for counts in ([],[1,2,3],[100]*8,[17]*32,list(range(1,33)),[2]*6+[32]*26):
            for matched in (True,False):
                a,b,f = cost(counts,width,matched)
                amounts,total = check.amounts(counts,width,matched)
                eq(a,amounts)
                assert sum(a)<=128 and max(a,default=0)<=16
                assert b==sum(min(16,v) for v in counts[:8])
                assert f==total
                if matched:
                    assert b==sum(a)
    assert cost([100]*8,32,True)==([16]*8,128,96)
    assert cost([100]*32,32,True)==([4]*32,128,0)
    assert cost([1]*32,16,True)[0]==[1]*8+[0]*8
    records = np.tile(np.arange(128,dtype='u2'),(96,1))
    records[:,0] = np.arange(96)
    q = records[:20,:96].copy()
    q[-1] = 9999
    letters = np.ones(10000,bool)
    index = Index(records,letters,1)
    old = index.search(q)
    new = search.lookup(index,q)
    flags = search.flags(new,records,np.arange(len(q)),letters)
    independent = check.access(records,q,new,1,letters,np.arange(len(q)),old)
    for k in search.RULES:
        eq(flags[k],independent[k])
        eq(new[k][-1],np.arange(16))
    assert new['Fair16_work'][-1,4]==16
    assert new['First16_work'][0,2]==new['Fair16_work'][0,2]
    assert (new['Fair16_visits']!=new['First16_visits']).any()
    synthetic()


def synthetic():
    x = np.arange(6144)
    truth = np.where(x%2==np.arange(2)[:,None],128,-1)
    extra = {'First16':np.stack([np.stack((i>=0,i>=0)) for i in truth])}
    recent = np.ones((6144,32))
    costs,choices,measure = {},{},[{},{}]
    for k in (*search.RUN,*search.BASE):
        found = (truth>=0)&(x%64==0)
        if k=='Fair16':
            found = (truth>=0)&(x%8==0)
        costs[k] = np.ones((2,6144,32))
        costs[k][found] -= .25
        ids = np.broadcast_to(np.arange(16),(2,6144,16)).copy()
        ids[:,:,0][found] = 128
        choices[k] = (ids,ids[:,:,:2])
        for b in (0,1):
            measure[b][k] = dict(first=found[b],two=found[b],covered=found[b],present=truth[b]>=0)
    work = dict(search={k:dict(reads=dict(total=100)) for k in ('Fair16','Sample')})
    def validate():
        result = stats.assess(truth,costs,recent,choices,extra,work)
        audit.evaluate(result,work,measure,costs,extra,recent)
        return result
    assert validate()['decision']=='success'
    work['search']['Fair16']['reads']['total'] = 111
    assert validate()['decision']=='negative'
    work['search']['Fair16']['reads']['total'] = 110
    costs['Shift'] = costs['Fair16']
    assert validate()['decision']=='negative'


if __name__=='__main__':
    assert __debug__
    tests()
    print('Clue quotas, cross-policy coverage and end-to-end decisions passed')
