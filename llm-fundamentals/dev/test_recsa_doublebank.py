"""F561. Saturated lists, admission priority and both cohort effects on synthetic data."""
import numpy as np

import audit561_search
import audit561_stats
import recsa_doublebank_search as search
import recsa_doublebank_stats as stats

eq = np.testing.assert_array_equal


def tests():
    terms = np.ones(10000,bool)
    x = np.tile(np.arange(128,dtype='u2'),(72,1))
    x[:,0] = np.arange(72)
    q = x[:40,:96]
    index = search.Index(x,terms,0)
    assert index.store['Lex'][7]==list(range(16))
    assert index.store['Reverse'][7]==list(range(56,72))
    eq(index.store['Sample'][7],np.sort(np.argsort(index.priority)[:16]))
    idx = index.search(q)
    truth = np.arange(40)
    check = audit561_search.capped(x,q,idx,0,terms,index.profile,truth)
    for k,v in search.coverage(idx,truth,x,terms).items():
        eq(v,check[k])
    assert stats.tests(dict(effect=dict(two=[.01,.01],balanced=[.0005,.0001]),
                            rescue=dict(two=[.005,.001],balanced=[.00021,.0001]),
                            cost=[-.001,-.00199]))==('success','success')
    assert stats.tests(dict(effect=dict(two=[.01,.01],balanced=[.0005,.0001]),
                            rescue=dict(two=[.005,.001],balanced=[.00021,.0001]),
                            cost=[-.001,-.002]))==('success','inconclusive')
    assert stats.tests(dict(effect=dict(two=[.009,.0001],balanced=[.1,.1]),
                            rescue={},cost=[]))==('negative','descriptive')
    synthetic()


def synthetic():
    x = np.arange(6144)
    labels = np.where((x[None]%2)==np.arange(2)[:,None],128,-1)
    baseline = dict(recent=np.ones((6144,32)),held=np.ones((2,3072,32)))
    access = {'Before':labels>=0}
    costs,choices,panel = {},{},[{},{}]
    for k in search.NAMES:
        valid = (labels>=0)&(x[None]%64==0)
        if k in ('Mix','Reverse','Sample'):
            favored = x<3072 if k=='Mix' else x>=3072
            valid = (labels>=0)&((x%8==0)|((x%4==0)&favored))
        price = costs[k] = np.ones((2,6144,32))
        price[valid] -= .25
        ids = np.broadcast_to(np.arange(16),(2,6144,16)).copy()
        ids[:,:,0][valid] = 128
        choices[k] = (ids,ids[:,:,:2])
        for b in (0,1):
            panel[b][k] = dict(first=valid[b],two=valid[b],covered=valid[b],present=labels[b]>=0)
    def validate():
        result = stats.assess(labels,choices,costs,baseline,access)
        audit561_stats.evaluate(dict(metrics=result,decision=result['decision']),panel,costs,
                        {k:v.any(0) for k,v in access.items()},baseline['recent'],baseline['held'])
        return result
    s = validate()
    assert s['decision']==s['earlier']['decision']==s['later']['decision']=='success'
    assert s['arrival']['effect']['two'][0]==.125
    assert s['arrival']['age']==s['arrival']['sample']=='success'
    costs['Shift'] = costs['Mix']
    assert validate()['decision']=='negative'


if __name__=='__main__':
    assert __debug__
    tests()
    print('Doubled index, age allocation and complete synthetic paired audit passed')
