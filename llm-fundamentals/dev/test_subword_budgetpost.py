"""F479. Hand-checked traversals and paired gate boundaries."""
import numpy as np

import posting_budget as p
import posting_scores as scores


def fixtures():
    eq = np.testing.assert_array_equal
    eq(p.plan(np.array([4,1,10,2]),7,'Even'),[2,1,1,2])
    eq(p.plan(np.array([4,1,10,2]),7,'Rescore'),[4,1,0,2])
    eq(p.plan(np.array([4,1,10,2]),7,'Long'),[0,0,7,0])
    eq(p.midpoints(np.arange(12),3),[2,6,10])
    tags = np.full((12,8),p.PAD,dtype='<u2')
    tags[:,0] = 4
    tags[[8,10],1] = 1
    tags[10,2] = 2
    tags[9,1] = 3
    letters = np.ones(10000,bool)
    letters[5] = False
    wt = np.ones(10000)
    wt[4] = 3
    ix = p.Index(tags,wt,letters)
    for text,cap in [([1,2,3,4],0),([5],12),([6],12)]:
        top,ids,stats = ix.query(np.array(text),'Rescore',cap)
        eq(top,np.arange(8))
        assert len(ids)==0 and stats==[0,0,0,8]
    a = np.array([4,1,1,2,3,5])
    top,ids,stats = ix.query(a,'Shortest',4)
    eq(top,[10,8,9,0,1,2,3,4])
    eq(ids,[8,10,9])
    assert stats==[4,3,0,5]
    for mode in p.METHODS:
        top,ids,stats = ix.query(a,mode,None)
        eq(top,[10,8,9,0,1,2,3,4])
        assert len(ids)==12 and stats==[16,12,96 if mode in ('Rescore','Long') else 0,9]
        eq(ix.query(np.r_[a,5],mode,3)[0],ix.query(a,mode,3)[0])
    assert not ix.total.any() and not ix.lookup.any()
    test = np.array([[4,1,2,1,3,1,4,5]],'<u2')
    eq(p.tag(test,np.arange(10000),letters),[[1,2,3,4]+[p.PAD]*4])
    ci = dict(coverage=[.25,.21],net=[.01,.001])
    rows = {m:dict(top8=v,retained=85,present=dict(visits=k),absent=dict(visits=k))
            for m,v,k in [('Rescore32',90,10),('Full',100,40)]}
    assert set(scores.decide(rows,ci).values())=={'success'}
    rows['Rescore32']['retained'] = 84
    assert scores.decide(rows,ci)['budget']=='negative'
    rows['Rescore32']['retained'] = 85
    rows['Rescore32']['top8'] = 89
    assert scores.decide(rows,ci)['scale']=='negative'
    rows['Rescore32']['top8'] = 90
    ci["net"][1] = 0.
    assert scores.decide(rows,ci)['budget']=='inconclusive'
    ci['coverage'][1] = .2
    assert scores.decide(rows,ci)['utility']=='inconclusive'
    ci['coverage'][0] = .24
    assert scores.decide(rows,ci)['utility']=='negative'
    mat = np.zeros((6,8),'<u4')
    mat[:,6] = [1,1,1,0,0,0]
    mat[:3,4] = 1
    mat[[1,2],5] = 1
    mat[1,7] = 1
    ref = mat.copy()
    ref[:3,5] = [1,1,0]
    results = dict(Full=(mat,ref),Rescore32=(mat,mat))
    row = scores.summarize(results)[0]['Rescore32']
    assert [row[k] for k in ['top1','top8','reached','lost','added','retained']]==[1,2,3,1,1,1]


if __name__=='__main__':
    fixtures()
    print('F479 sparse retrieval, known slots, zero caps, ties, visits and decisions passed.')
