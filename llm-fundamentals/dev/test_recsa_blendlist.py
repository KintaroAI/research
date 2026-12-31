"""F555. Synthetic controls for caps, ties, damaged rank and full-panel decisions."""
import numpy as np
from recsa_blendlist_index import assemble,alternate,index,postings,budget
from recsa_blendlist_stats import criteria,measure,METHODS,REFERENCES
eq = np.testing.assert_array_equal


def tests():
    a = np.arange(32).reshape(2,16)
    b = 100+a
    eq(alternate(a,a),a)
    eq(alternate(a,b)[:,::2],a[:,:8])
    eq(alternate(a,b)[:,1::2],b[:,:8])
    eq(assemble(a,b,a,b)['Shift'][:,1::2],b[::-1,:8])
    eq(alternate(a,a[:,::-1])[:,:4],a[:,[0,15,1,14]])
    assert budget(49152,29)==(584,87) and budget(49152,64)==(1150,192)
    rows = np.zeros((96,128),'u2')
    rows[:,:8] = np.arange(96)[:,None]
    flags = np.ones(10000,bool)
    idx = index.Posting(rows,flags)
    for prompt in (np.full(96,999),np.arange(96),np.tile([2,0],48)):
        result,work = postings(idx,prompt,8)
        assert len(set(result))==16 and work[2]<=128
        reference,info = idx.query(prompt)
        wide,counters = postings(idx,prompt,16)
        eq(wide,[k for _,k in reference[:16]])
        eq(counters,info)
    order,w = postings(idx,np.full(96,999),8)
    assert w[4]==16
    eq(order,np.arange(16))
    good = dict(present=[.0015,.00001],missing=[-.001,-.00199],balanced=[.00075,.00001],
                two=[30,1],covered=[60,1])
    values = {k:dict(effects=good.copy(),harm=.02) for k in REFERENCES}
    assert criteria(values)['decision']=='success'
    values['Even']['effects']['covered'] = [60,0]
    assert criteria(values)['decision']=='inconclusive'
    values['RareKeys']['harm'] = .0201
    assert criteria(values)['reader']=='negative'
    values['Tree']['effects']['balanced'] = [0,-.001]
    values['RareKeys']['harm'] = .01
    assert criteria(values)['reader']=='negative'
    values['Even']['effects']['two'] = [29,1]
    assert criteria(values)['two']=='negative'
    synthetic()


def synthetic():
    n = 3072
    panel = dict(pairs=np.arange(2*n).reshape(2,n),recent=np.ones((2*n,32)))
    views,prices = {},{}
    for k in METHODS:
        present = np.zeros(2*n,dtype=bool)
        present[:n:16 if k in ('Mix','Exact') else 32] = True
        if k=='Tree':
            present[:n:16] = True
        if k=='Wide':
            present[:n:16] = False
        hit = np.zeros((2*n,2),bool)
        hit[:,0] = present
        views[k] = dict(ids=np.tile(np.arange(16),(2*n,1)),hit=hit,covered=present)
        p = prices[k] = panel['recent'].copy()
        if k=='Mix':
            p[present] -= .125
    stats = measure(panel,views,prices)
    assert stats['decision']=='success'
    assert stats['effects']['Even']['flow']['two']['new']==[96,.125/32]
    assert stats['wide']['Even']['effects']['two'][0]==-96
    assert stats['shared']['full']['omitted']==96
    import audit555_stats
    source = {k:dict(**v,all=v['covered']) for k,v in views.items()}
    panel['present'] = np.arange(2*n)<n
    audit555_stats.evaluate(source,prices,panel,stats)
    prices['Shift'] = prices['Mix']
    damaged = measure(panel,views,prices)
    assert damaged['reader']=='negative'
    audit555_stats.evaluate(source,prices,panel,damaged)


if __name__=='__main__':
    assert __debug__
    tests()
    print('Fallback, rotation, overlap and aggregate criteria passed')
