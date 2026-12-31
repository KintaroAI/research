"""F571. Saturation, duplicated tags, partial lists, accounting and decisions."""
import numpy as np

import audit571_search as check
import audit571_stats as audit
import recsa_pairclue_search as search
import recsa_pairclue_stats as stats
from recsa_doublebank_search import Index

eq = np.testing.assert_array_equal


def paired(records,q,df,letters,b,actual,damaged):
    index = Index(records,letters,b)
    old = index.search(q)
    z,info = search.lookup(index,q,df)
    flags = search.flags(z,records,actual,letters,df)
    independent = check.access(records,q,z,b,letters,actual,old,df,info)
    for k in search.RUN:
        eq(flags[k],independent[k])
    if damaged:
        assert np.any(z['Shift']!=z['Half'])
        assert np.any(z['Shift_visits']!=z['Half_visits'])
        assert flags['Half'][0].any()
    previous = dict(Lex_work=old['Lex_work'],Sample_work=old['Sample_work'])
    work = search.costs([z,z],[previous,previous],[index.profile]*2,[info]*2,99,128)
    items = dict(**z,Mix_work=previous['Lex_work'],Sample_work=previous['Sample_work'])
    audit.cost(work,[items,items],[46,53])
    return z


def tests():
    slots = np.arange(255)
    for lengths in ((90,128),(1,3,80),(11,),(),(0,2,1)):
        lists = [(n,sum(lengths[:i])) for i,n in enumerate(lengths)]
        rows = [list(range(start,start+n)) for n,start in lists]
        for cap in range(129):
            eq(search.get(slots,lists,cap),check.take(rows,cap))
    rng = np.random.default_rng(5711)
    records = rng.integers(0,36,size=(96,128),dtype='u2')
    q = records[:20,:96].copy()
    q[-1] = 9999
    q[-2] = 3
    letters = np.ones(10000,bool)
    letters[9999] = False
    df = np.arange(10000,dtype='u4')
    z = paired(records,q,df,letters,1,np.arange(len(q)),False)
    eq(z['Tags'][-1],np.arange(16))
    assert z['Pair_work'][-2,2]==0
    assert z['Pair_work'][-2,4]==16
    rare = np.tile(np.arange(16,dtype='u2'),(32,8))
    rare[:,2:] = 9999
    z = paired(rare,rare[:8,:96],df,letters,0,np.arange(8),False)
    assert np.all(z['Pair_probes'][:,1:3]==1)
    synthetic()

def synthetic():
    x = np.arange(6144)
    truth = np.where(x%2==np.arange(2)[:,None],128,-1)
    extra = {'Pair':np.stack([np.stack((i>=0,i>=0)) for i in truth])}
    recent = np.ones((6144,32))
    costs,choices,measure = {},{},[{},{}]
    for k in (*search.RUN,*search.BASE):
        found = (truth>=0)&(x%64==0)
        if k=='Half':
            found = (truth>=0)&(x%8==0)
        costs[k] = np.ones((2,6144,32))
        costs[k][found] -= .25
        ids = np.broadcast_to(np.arange(16),(2,6144,16)).copy()
        ids[:,:,0][found] = 128
        choices[k] = (ids,ids[:,:,:2])
        for b in (0,1):
            measure[b][k] = dict(first=found[b],two=found[b],covered=found[b],present=truth[b]>=0)
    work = dict(search={k:dict(reads=dict(total=100)) for k in ('Half','Sample')})
    def validate():
        result = stats.assess(truth,costs,recent,choices,extra,work)
        audit.evaluate(result,work,measure,costs,extra,recent)
        return result
    assert validate()['decision']=='success'
    work['search']['Half']['reads']['total'] = 111
    assert validate()['decision']=='negative'
    work['search']['Half']['reads']['total'] = 110
    costs['Shift'] = costs['Half']
    assert validate()['decision']=='negative'


if __name__=='__main__':
    assert __debug__
    tests()
    print('Pair tags and visits, cross-policy coverage and end-to-end decisions passed')
