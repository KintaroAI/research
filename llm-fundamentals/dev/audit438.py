"""Check privileged placements, access, scores and paired effects using NumPy only."""
import sys
from pathlib import Path
import numpy as np
from audit257 import load,digest


def audit(out,*args):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert load(out/'setup.json')['f431']==digest(args[-1]/'verified.json')
    assert r['raw']==digest(out/'outputs.npz')
    rows = dict(np.load(out/'outputs.npz'))
    ids = np.random.default_rng(4381).integers(128,size=(5000,128))
    for case in ['Base','Lead4096','Gap4096','Lead16384','Gap16384']:
        scores = {}
        for name in ('Score','Exact','Sham'):
            p = case+'_'+name+'_'
            stat = r[case][name]
            raw = rows[p+'scores']
            assert raw.shape==(128,2,2)
            change = raw[:,[0,1],[0,1]]-raw[:,[0,1],[1,0]]
            scores[name] = (change.min(1)>0).astype(int)
            assert sum(scores[name])==stat['wins']
            np.testing.assert_allclose(stat['median'],np.median(change.mean(1)))
            cue = rows[p+'cue'][:,None,None,None,None]
            first = rows[p+'parents']*8
            which = cue^(32 if name=='Sham' else 0)
            if name!='Score':
                assert ((first<=which)&(which<first+8)).any(-1).all()
            visible = ((first<=cue)&(cue<first+8)).any(-1)
            assert visible.sum()==stat['heads'] and visible.reshape(256,-1).any(1).sum()==stat['exposed']
            w = rows[p+'mass']
            assert np.all(w>=0) and np.all(w<=1) and np.all(w[~visible]==0)
            assert w.mean()==stat['mean'] and w.reshape(256,-1).max(1).mean()==stat['strongest']
            assert np.all(rows[p+'coverage']==rows[p+'q'][:,None,None,None]+1)
            np.testing.assert_array_equal(rows[p+'work'],rows[case+'_Score_work'])
        for k in ['Score','Sham']:
            diff = scores['Exact']-scores[k]
            expected = [diff.sum(),*np.quantile(diff[ids].sum(1),[.025,.975])]
            np.testing.assert_allclose(r[case]['vs'+k],expected)
    gap,lead = r['Gap4096'],r['Lead4096']
    worst = np.minimum(gap['vsScore'],gap['vsSham'])
    valid = gap['Exact']['wins']>=32 and worst[0]>=10 and lead['Exact']['wins']>=.8*lead['Score']['wins']
    assert r['decision']==('negative' if not valid else 'success' if worst[1]>0 else 'inconclusive')
    print('CPU verified intervention, exact exposures, work and paired decision.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
