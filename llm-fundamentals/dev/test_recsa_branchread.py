"""F533. Synthetic checks before applying a frozen merger to F528."""
import numpy as np
import torch
from recsa_branchread import corrected,changed
from recsa_branchmass import decision,compare,effect,ORDERS,MODES
from recsa_merger import Merge
import audit533

eq = np.testing.assert_array_equal


@torch.no_grad()
def fixtures():
    ids = np.array([[2,1,0]])
    leaves = np.zeros((3,128))
    q = np.ones((1,128))
    eq(corrected(ids,leaves,q,np.zeros(3)),ids)
    eq(corrected(ids,leaves,q,np.array([2.,1.,0.])),[[0,1,2]])
    rng = np.random.default_rng(5331)
    k = rng.normal(size=(640,128)).astype('f4')
    k /= np.linalg.norm(k,axis=1,keepdims=True)
    v = dict(Hard_keys=k,Hard_queries=k[:1],borders=np.array([0,len(k)]))
    got = changed(v,Merge('Residual'))
    eq(got['MeanRaw_idx'],got['ResidualRaw_idx'])
    assert got['MeanRaw_idx'][0,0]==0 and got['Mean_work'][0]==got['Residual_work'][0]
    assert got['DamagedRaw_idx'][0,0]!=0
    checks = [dict(total=[total,lo],later=[late]) for total,lo,late in
              [(8,1,0),(8,0,0),(7,1,1),(8,1,-1)]]
    assert [decision(c,102,100,8) for c in checks]==['success','inconclusive','negative','negative']
    assert decision(checks[0],103,100,8)=='negative'
    x = np.arange(384)%2==0
    eq(effect(x,~x)['difference'],[384]*3)
    a = dict(positions=np.arange(0,384*64,8),cue=np.arange(0,384*64,64),tgt=np.tile([4,7],(384,1)))
    for m in MODES:
        a[m+'_work'] = np.full(384,120)
    for m in ('Age4','Oracle',*(t+s for t in (*MODES,'Scan') for s in ORDERS)):
        hit = rng.integers(8,size=384)
        if m=='Oracle':
            hit.fill(0)
        if m=='Age4':
            hit.fill(7)
        a[m+'_idx'] = np.arange(384)[:,None]*8+(hit[:,None]+np.arange(8))%8
        scores = (hit==0)[:,None,None]*np.eye(2)[None,:,:]
        a[m+'_scores'] = scores
        a[m+'_first'] = np.where((hit==0)[:,None],a['tgt'],1)
    report = compare(a)
    audit533.outcomes(a,report)


if __name__=='__main__':
    fixtures()
    print('Ragged tree, score tie, damage, paired strata and outcomes passed')
