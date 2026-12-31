"""F519. Known and damaged paths, equal budgets, first-choice losses and interval gates."""
import numpy as np
import recsa_diversity_search as s
import recsa_diversity_metrics as m
from audit519 import test_rows
from audit519_search import rebuild,audit_path


def trace():
    k = np.random.default_rng(5191).standard_normal((600,12))
    q = k[119].copy()
    k /= np.linalg.norm(k,axis=1,keepdims=True)
    k = k.astype(np.float32)
    for typ in s.MODES:
        i = s.tree.levels(k,s.MODES[typ],s.seed(typ,0))
        pos = s.walk(i,q,16,280)
        nodes,values,raw,beam,j = pos
        ref = rebuild(k,typ,0)
        audit_path(ref,q,16,280,nodes,values,beam,raw,j,s.storage(i))
        assert np.isclose(k[nodes[j,2]]@q,values[j])
        for n in (raw,raw+1):
            a,b,r,w,z = s.walk(i,q,16,n)
            audit_path(ref,q,16,n,a,b,w,r,z,s.storage(i))
        broken = values.copy()
        broken[-1] += .1
        try:
            audit_path(ref,q,16,280,nodes,broken,beam,raw,j,s.storage(i))
        except AssertionError:
            pass
        else:
            raise AssertionError('damaged score accepted')
    index = s.tree.levels(k,'Group',0)
    complete = sum(len(children) for _,children in index[0])
    a,b,_,_,j = s.walk(index,q,len(k),complete)
    assert a[j,2]==119 and np.isclose(b[j],np.linalg.norm(q))
    reversed_q = -q
    a,_,_,_,j = s.walk(index,reversed_q,len(k),complete)
    assert a[j,2]!=119
    assert s.select([(10,.3),(5,.3),(1,.1)])==1
    assert s.select([(19,.6),(19,.6)])==0
    assert s.select([(19,.7),(19,.8)])==1


def aggregate():
    # Construct a fully synthetic panel. The unchosen Two proposal wins whenever
    # the best-scoring proposal is wrong by construction.
    rng = np.random.default_rng(5195)
    x = rng.standard_normal((600,8))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    pos = 32+8*np.arange(600)
    q = rng.normal(size=(1,8))
    case = s.route(x,q,pos,np.array([0,len(x)]))
    tags = ['G8','S8']
    chosen = case['Two_selection'][0]
    cue = case[tags[1-chosen]+'_proposal'][0]
    assert cue!=case['Two_proposal'][0]
    full = pos[(x@q[0]).argmax()]
    n = np.arange(128)
    a = dict(tgt=np.tile([1,2],(128,1)),oracle=n<90)
    yes = np.array([[-1.,-2.],[-2.,-1.]])
    no = np.array([[-1.,-2.],[-1.,-2.]])
    def put(k,ok):
        a[k+'_scores'] = np.where(ok[:,None,None],yes[None],no[None])
        a[k+'_first'] = np.where(ok[:,None],a['tgt'],1)
    for c in ('Lead','Gap'):
        a.update({c+k:np.repeat(v,128,axis=0) for k,v in case.items()})
        a[c+'_positions'],a[c+'_borders'] = np.tile(pos,128),600*np.arange(129)
        a[c+'_q'] = np.full(128,16382)
        a[c+'_cue'] = np.full(128,cue)
        for m0,u in [('Scan',full),('Group',cue),('Shuffle',full)]:
            a[c+m0+'_proposal'] = np.full(128,u)
        put(c+'Age4',n<(83 if c=='Lead' else 0))
        for name in (*s.COMPONENTS,*s.POLICIES,'Group','Shuffle','Scan'):
            t = c+name
            origin = a[t+'_proposal']
            a[t+'_address'] = np.column_stack((origin,a[c+'_q']-128,origin//512))
            a[t+'_weights'] = np.zeros((128,2,4,4,8))
            cost = 280 if name in s.POLICIES else a[t+'_nodes'].shape[1] if name in s.COMPONENTS else 600
            a[t+'_cost'] = np.full(128,cost)
            put(t,(n<90)&(origin==cue))
    result = m.summary(a)
    assert result['Gap']['Two']['dropped_win']==90 and result['Gap']['Two']['wins']==0
    assert result['Gap']['Two']['rejects']==128
    ref = {'original_True128_'+k:a['GapGroup_'+k] for k in ('scores','first')}
    for c in ('Lead','Gap'):
        test_rows(a,c,result[c],ref)


def fixtures():
    trace()
    aggregate()
    def grade(gain=5,low=1,keep=75,wins=10):
        return m.decision({'Age4':dict(change=[wins,2,30]),'One':dict(change=[gain,low,11])},
                          {'Age4':dict(held=keep)},'One')
    assert grade()=='success' and grade(gain=0)=='negative'
    assert grade(keep=74)=='negative' and grade(low=0)=='inconclusive'
    assert grade(wins=9)=='negative'


if __name__=='__main__':
    fixtures()
    print('Known answers, damaged paths, partial expansions, aggregation and gates passed.')
