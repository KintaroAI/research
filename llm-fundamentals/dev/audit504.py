"""F504. Independent accounting for coverage, work, forecasts and identity retention."""
import sys
from pathlib import Path
import numpy as np
from subword_common import HERE,load,digest,stream

eq = np.testing.assert_array_equal


def paired(x):
    indices = np.random.default_rng(5041).choice(len(x),(5000,len(x)),replace=True)
    return [float(np.mean(x)),*np.percentile(x[indices].mean(1),[2.5,97.5]).tolist()]


def correct(z):
    return np.logical_and(z[:,0,0]>z[:,0,1],z[:,1,1]>z[:,1,0]).astype(int)


def budget(width):
    t = np.arange(1,4097)
    top = (t+63)//64
    allmid = (t+7)//8
    mid = allmid-8*(top-width).clip(min=0)
    bottom = t-8*(allmid-width).clip(min=0)
    expected = np.stack((top,(top-width).clip(min=0),mid,(mid-width).clip(min=0),bottom,bottom),1)
    eq(expected[:,1::2]@[64,8,1],t)
    return expected.reshape(-1,3,2)


def audit(out,f257,*archives):
    setup = load(out/'setup.json')
    spec = HERE.parent/'tasks/00492-recsa-nearest.json'
    assert digest(spec)==setup['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for k,d in setup['code'].items():
        assert digest(HERE/(k+'.py'))==d
    for num,path in zip([257,415,423,420,431,433,435,496,499],[f257,*archives],strict=True):
        assert digest(path/'verified.json')==setup['f'+str(num)]
        assert load(path/'verified.json')==load(path/'scores.json')
    assert setup['leaves']==digest(out/'control.npz')
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert s['raw']==digest(out/'outputs.npz')
    a = dict(np.load(out/'outputs.npz'))
    with np.load(archives[-1]/'outputs.npz') as ref:
        for k in ['prompts','tgt','q','cue','chosen','target','Full_scores','Full_first','Full_choice','Full_bits']:
            eq(a[k],ref[k])
        for k in ['choice','bits','scores','first','work']:
            eq(a['Search8_'+k],ref['AbsoluteCount_'+k])
    eq(a['target'].ravel(),stream(f257,'report')[1:65537])
    full = correct(a['Full_scores'])
    assert full.sum()==78
    eq(a['Search8_leaves'],np.load(out/'control.npz')['leaves'])
    for width,names in [(8,['Search8','Early4','Near4','Recent8']),(16,['Search16','WideNear8'])]:
        costs = budget(width)
        for name in names:
            for w in a[name+'_work']:
                eq(costs,w)
            leaves = a[name+'_leaves']
            assert leaves.shape==(128,2,4,4,8*width)
            assert leaves.min()>=-1
            for i,q in enumerate(a['q']):
                slots = leaves[i].reshape(32,-1)
                count = costs[q,2,1]
                assert (slots[:,count:]==-1).all()
                valid = slots[:,:count]
                assert valid.min()>=0 and np.all(valid[:,-1]==q) and np.all(np.diff(valid)>0)
                assert (valid[:,::8]%8==0).all()
                for j in range(1,8):
                    assert (valid[:,j::8]==valid[:,:count-j:8]+j).all()
                if name=='Recent8':
                    eq(valid[0],np.arange(q-count+1,q+1))
            row = s['results'][name]
            z = a[name+'_scores']
            assert z.max()<=0 and np.isfinite(z).all()
            wins = correct(z)
            same = int((wins*full).sum())
            assert same==row['same'] and wins.sum()==row['pairs']
            assert row['change']==paired(128*(wins-full))
            assert row['both']==sum(all(c in edit for edit in pair)
                                   for c,pair in zip(a['cue'],leaves,strict=True))
            assert row['first']==np.count_nonzero(a[name+'_first']==a['tgt'])
            bits = a[name+'_bits']
            assert row['bits']==np.mean(bits) and bits.min()>=0
            assert row['extra']==paired((bits-a['Full_bits']).mean(1))
            ok = (a[name+'_choice']==a['target']).astype(float)
            assert row['correct']==ok.sum()
            assert row['error']==paired(((a['Full_choice']==a['target'])-ok).mean(1))
            for other in names:
                if other!=name:
                    assert row['saving'][other]==paired((a[other+'_bits']-bits).mean(1))
            point = row['extra'][0]<.02 and row['error'][0]<.005
            bound = row['extra'][2]<.02 and row['error'][2]<.005
            assert s['replacement'][name]==('negative' if same<71 or not point else
                                             'success' if bound else 'inconclusive')
    for k,name,base in [('primary','Near4',['Search8','Early4']),('wide','WideNear8',['Search16'])]:
        r = s['results'][name]
        allowed = r['same']>=71 and all(r['saving'][b][0]>=.01 for b in base)
        enough = all(r['saving'][b][1]>0 for b in base)
        assert s[k]==('negative' if not allowed else 'success' if enough else 'inconclusive')
    print('Checked forecast costs, same story wins, complete leaf groups, work, intervals and gates')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
