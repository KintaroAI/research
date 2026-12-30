"""F349. Choose the mixture on pilot stories and test precommitted comparisons."""
import numpy as np
from vote_lookup import METHODS

GRID=(0.,.001,.005,.01,.02,.05,.10,.20)


def cost(reader,votes,weight):
    assert reader.shape==votes.shape
    assert 0<=weight<=1 and np.all((0<=votes)&(votes<=1))
    if weight==0:
        return reader.copy()
    values=-np.log2((1-weight)*np.exp2(-reader)+weight*votes)
    assert np.isfinite(values).all()
    return values


def pilot(reader,table):
    curves={}
    chosen={}
    for method in METHODS:
        x=table['votes_'+method]
        curves[method]=[float(cost(reader,x[:,0],w).mean()) for w in GRID]
        chosen[method]=GRID[int(np.argmin(curves[method]))]
    chosen['Beam']=chosen['Packed']
    return dict(weights=chosen,grid=list(GRID),curves=curves)


class Bootstrap:
    """Each story brings four targets. Keep the original quartets together."""
    def __init__(self,quartets):
        self.groups=quartets
        assert len(quartets)==8192
        np.testing.assert_array_equal(np.bincount(quartets),np.full(2048,4))
        sample=np.random.default_rng(3492).integers(2048,size=(5000,2048),dtype='i4')
        self.weights=np.stack([np.bincount(row,minlength=2048) for row in sample])/2048

    def __call__(self,x):
        quartets=np.bincount(self.groups,weights=x.reshape(8192,4).mean(1),minlength=2048)/4
        draws=self.weights@quartets
        return dict(estimate=float(x.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def summary(reader,table,weights,bootstrap):
    bits={'Reader':reader}
    views={}
    for name in METHODS:
        row=table['votes_'+name]
        a,b=[cost(reader,x,weights[name]) for x in row.T]
        bits[name]=a
        bits[name+'Permuted']=b
        views[name]=dict(bits=float(a.mean()),permuted=float(b.mean()),weight=weights[name],
                         gain=bootstrap(reader-a),over_permuted=bootstrap(b-a),
                         permuted_gain=bootstrap(reader-b))
    n=table['Literal'][:,0]
    bins={'short':n<=1,'middle':(n>=2)&(n<=3),'long':n>=4,'exact':n==16}
    groups={k:dict(count=int(mask.sum()),bits={name:float(x[mask].mean()) for name,x in bits.items()}
                  if mask.any() else {}) for k,mask in bins.items()}
    compare={k:bootstrap(bits[k]-bits['Packed']) for k in ('Float','Literal','Beam')}
    compare['retained']=bootstrap(reader-bits['Beam']-.7*(reader-bits['Packed']))
    return dict(reader=float(reader.mean()),arms=views,groups=groups,compare=compare)


def judge(scores):
    main=scores['arms']['Packed']
    a,b=main['gain'],main['over_permuted']
    detail=scores['compare']['retained']
    if main['weight']==0 or a['estimate']<.005 or b['estimate']<=0:
        return 'negative','untested'
    if min(a['ci95'][0],b['ci95'][0])<=0:
        return 'inconclusive','untested'
    return 'success',('negative' if detail['estimate']<0 else
                      'success' if detail['ci95'][0]>=0 else 'inconclusive')


def evaluate(reader,table,weights,quartets):
    bootstrap=Bootstrap(quartets)
    selected=summary(reader,table,weights,bootstrap)
    fixed=summary(reader,table,{k:.01 for k in METHODS},bootstrap)
    stats={}
    for k in METHODS:
        v=table['votes_'+k]
        stats[k]=dict(any=(v>0).mean(0).tolist(),share=v.mean(0).tolist())
    tag,retention=judge(selected)
    return dict(decision=tag,retention=retention,selected=selected,fixed=fixed,votes=stats)
