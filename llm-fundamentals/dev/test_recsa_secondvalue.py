"""F576. Regression counterexamples, causal score inputs and decision boundaries."""
import numpy as np

import recsa_secondvalue_model as model
import recsa_secondvalue_read as read
from recsa_selectread_read import route
from recsa_secondvalue_stats import verdict,compare


def checks():
    eq = np.testing.assert_array_equal
    close = np.testing.assert_allclose
    y = np.tile([-1.,1.],32)
    x = np.column_stack((y,np.ones(64)))
    params = model.ridge(x,y)
    # One standardized linear column. Its square and other columns are constant.
    close(params['coeff'],[1/1.1,0,0,0,0],atol=1.e-12)
    close(params['intercept'],0.,atol=1.e-12)
    eq(model.quota(y),y>0)
    eq(model.quota(np.ones(64)),np.arange(64)<32)
    eq(model.random_half(),route(np.zeros(6144))['RandomHalf'])
    rng = np.random.default_rng(5761)
    scores = rng.normal(size=(64,16))
    cosine = rng.random((64,2))
    price = rng.random((64,96))
    ref = rng.random((64,64))
    w = rng.random((64,3))
    mat = model.features(scores,cosine,price,ref,w[:,1])
    fit = model.fit(mat,mat[:,9],mat[:,9]>0)
    for k in model.RULES:
        take,score = read.choose(k,scores,cosine,price,ref,w,fit,None)
        expected = model.evaluate(k,mat,fit)
        close(score,expected,atol=1.e-12)
        eq(take,model.quota(expected))
        assert take.sum()==32
        if k in ('Rank','Score','Half'):
            # These rules cannot depend on any reader output.
            again = read.choose(k,scores,cosine,None,None,None,fit,None)
            eq(again[0],take)
            eq(again[1],score)
    assert np.corrcoef(model.evaluate('Visible',mat,fit),mat[:,9])[0,1]>.99
    budget = dict(hidden_saved=.15,output_saved=.15)
    ci = dict(advantage=[.1,.02],extra=[.001,0,.00199],harm=[.02],above90=[.1,.05])
    row = dict(effects=ci,retained=.95,work=dict(batches={'64':budget}))
    assert verdict(row)=='success'
    assert verdict(dict(row,retained=.949))=='negative'
    assert verdict(dict(row,effects=dict(ci,advantage=[.1,-.01])))=='inconclusive'
    # Exercise the entire decision path with identical non-random and random
    # budgets, all second calls valuable, no true sources in either shortlist.
    a = dict(pairs=np.arange(6144).reshape(2,-1),hit=np.zeros((6144,2),bool),
             recent=np.full((6144,32),2.))
    example = {}
    for k in model.MODES:
        n = dict(First=0,Both=64).get(k,32)
        take = np.tile(np.arange(64)<n,96)
        work = [n,n,64*382+255*n,64*224+128*n]
        example[k] = dict(cost=a['recent']-take[:,None],take=take,counts=np.tile(work,(96,1)))
    r = compare(a,example)
    assert r['decision']=='negative' and r['rows']['Visible']['retained']==.5
    assert r['rows']['Visible']['effects']['advantage']==[0.,0.,0.]


if __name__=='__main__':
    checks()
    print('Regression optimum, rank-only isolation, tie order, budgets and verdicts confirmed.')
