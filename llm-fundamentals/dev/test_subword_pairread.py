"""F488. Check strict cutoffs, causal priors and both sides of every gate."""
from copy import deepcopy

import numpy as np

import audit488
import pairread_score as score
from pairread_data import METHODS,N
from silence_rule import assignment,read

eq = np.testing.assert_array_equal
near = np.testing.assert_allclose


def pricing():
    cuts = dict(old=1.,cut=2.)
    slots = np.tile(np.arange(8),(4,1))
    prices = np.zeros((4,8,32,2),'f8')
    prices[:,1:,0,0] = np.arange(4)[:,None]*np.log(2.)
    z = score.rank(prices,slots,cuts)
    near(z['gap'],np.arange(4))
    eq(z['winner'],[0]*4)
    eq(z['Soft'],[.0625,.0625,.75,.75])
    eq(z['Selective'],[0.,0.,0.,.75])
    for k in ('Soft','Selective'):
        weights = assignment(k,np.tile(z['gap'],768),cuts['old'],cuts['cut'])
        eq(weights,np.tile(z[k],768))
        out,ok = audit488.choice(dict(z,observed=prices,slots=slots,
                     future=np.zeros((4,32,2))),np.zeros(4),k,cuts,np.ones((4,32)))
        eq(ok,np.ones(4,bool))
        eq(out['High'],z[k]==.75)
    observed = np.ones((4,32))
    other = np.full_like(observed,100)
    prior = np.array([0.,.0625,.75,.75])
    row = read(observed,other,prior)
    eq(row['Positions'],[823,950,950,950])
    near(-32*row['Gain'],[0,-np.log2(.9375),2,2],atol=1.e-12)
    other[:,15:] = 0
    new = read(observed,other,prior)
    eq(new['Cost'][:,:15],row['Cost'][:,:15])
    eq(new['Weight'][:,:16],row['Weight'][:,:16])
    eq(row['Cost'][0],observed[0])
    assert np.max(-32*new['Gain'])<=2+1.e-10


def aggregation():
    banks = []
    for b in (0,1):
        support = np.arange(N)//768==b
        visible = np.where(support,1,-1)
        labels,group = dict(truth=visible),{}
        recent = np.full((N,32),2.)
        located = np.full((N,32),1.)
        for k in METHODS:
            slots = np.tile(np.arange(8),(N,1))
            ok = support.copy()
            if k=='Rescore32':
                ok &= np.arange(N)%2==0
            costs = np.where(ok[:,None],located,recent)
            raw = np.stack([costs,0*costs],axis=2)*np.log(2.)
            group[k] = dict(slots=slots,winner=ok.astype(int),future=raw,
                            Soft=np.where(ok,.75,.0625),Selective=np.where(ok,.75,0.))
            labels[k+'Work'] = np.ones((N,14),'i4')
        banks.append(score.outputs(group,labels,recent,located))
    table = score.combine(banks)
    report = score.assess(table,score.interval())
    assert all(v=='success' for v in report['decision'].values())
    audit488.inspect(table,report,audit488.sample())
    for path,key,i,value,which,expected in [
        (['transfer','Soft'],'full',0,.009,'Soft','inconclusive'),
        (['transfer','Soft'],'keep95',0,-.0001,'Soft','negative'),
        (['transfer','Selective'],'keep90',1,0,'Selective','inconclusive'),
        (['transfer','Selective'],'missing',1,-.00101,'Selective','inconclusive'),
        (['extra'],'by_bank',1,-.002,'singleton','negative'),
        (['extra'],'present',1,0,'singleton','inconclusive'),
        (['extra'],'missing',0,-.002,'singleton','negative'),
        (['arms','PairSelective','absent'],'margin',2,.03001,'permission','inconclusive'),
        (['arms','PairSelective','absent'],'harm',0,.031,'permission','negative'),
        (['arms','PairSelective','absent'],'gain',1,-.0021,'permission','inconclusive'),
        ([],'trust',0,-.001,'permission','negative'),
    ]:
        copy = deepcopy(report)
        node = copy
        for name in path:
            node = node[name]
        node[key][i] = value
        state = dict(singleton=score.singleton(copy['extra']),permission=score.permission(copy),
                     **{p:score.preserve(x) for p,x in copy['transfer'].items()})
        assert state==audit488.decisions(copy) and state[which]==expected


def fixtures():
    pricing()
    aggregation()
    mat = np.arange(128,dtype='u2').reshape(2,64)
    cuts = np.stack([mat[0,:32],mat[1,32:],np.arange(50,82,dtype='u2')])
    eq(audit488.overlaps(mat,cuts),[True,True,False])
    eq(audit488.overlaps(mat[:0],cuts),[False]*3)


if __name__=='__main__':
    fixtures()
    print('Passed cutoffs, terminal and causal scoring, overlap, paired and work controls.')
