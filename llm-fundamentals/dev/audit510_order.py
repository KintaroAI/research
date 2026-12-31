"""F510. Recount after preserving the two FP64 log-odds differences.

The original audit510.py is pinned by the GPU run and kept for reproduction.
This independent recount also checks candidate overlaps and cue formatting.
"""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,digest,load

eq = np.testing.assert_array_equal


def strict(z):
    return np.logical_and(z[:,0,0]>z[:,0,1],z[:,1,1]>z[:,1,0]).astype(int)


def ci(v):
    n = len(v)
    sample = np.random.default_rng(5101).choice(n,(5000,n),replace=True)
    return [float(v.sum()),*np.percentile(v[sample].sum(1),[2.5,97.5]).tolist()]


def judge(x,y,pos=False):
    if x[0]<10 or (y[0]<=0 if pos else y[0]<10):
        return 'negative'
    return 'success' if x[1]>0 and y[1]>0 else 'inconclusive'


def audit(out,*parents):
    setup = load(out/'setup.json')
    spec = HERE.parent/'tasks/00498-recsa-reopen.json'
    assert digest(spec)==setup['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for name,h in setup['code'].items():
        assert digest(HERE/(name+'.py'))==h
    archives = dict(zip([257,415,423,420,431,433,435,480,492,503,505,506],parents,strict=True))
    for num,path in archives.items():
        assert digest(path/'verified.json')==setup['f'+str(num)]
        assert load(path/'verified.json')==load(path/'scores.json')
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['raw']==digest(out/'outputs.npz')
    assert s['setup']==digest(out/'setup.json')
    a = dict(np.load(out/'outputs.npz'))
    with np.load(archives[431]/'predictions.npz') as ref:
        for k in ('chosen','cue','insert','tgt'):
            eq(a[k],ref[k])
        eq(a['q'],ref['q']+15360)
    pieces = load(archives[257]/'pieces.json')
    for left,right in zip(a['cue_ids'].ravel(),a['tgt'].ravel(),strict=True):
        x,y = bytes.fromhex(pieces[left]),bytes.fromhex(pieces[right])
        assert x==y or x==b' '+y or y==b' '+x
    q,c = a['q'],a['cue']
    assert q.shape==c.shape==(128,)
    assert np.all(c<a['insert']) and np.all(a['insert']<=q-15360)
    with np.load(archives[506]/'outputs.npz') as ref:
        eq(a['reference'],ref['reference'])
        for date,arm in [('Lead','Intact'),('Gap','Age4')]:
            for key in ('cue','q','scores','first'):
                eq(a[arm+'_'+key],ref['Age4'+date+key])
        layout = ref['16384wide'][q//128]
    assert np.sum(strict(a['reference'])*strict(a['Intact_scores']))>=71
    eq(c,a['Age4_cue'])
    eq(q,a['Age4_q'])
    lo,n = layout[:,:,0],layout[:,:,1]
    contains = (lo<=c[:,None]) & (lo+n>c[:,None])
    assert (contains.sum(1)==1).all()
    eq(a['slot'],layout[contains])
    assert np.all(a['slot'][:,1]==512)
    # Every old group has weight 8, regardless of its scale. One row is expanded.
    exact = q%128+513
    original = exact+(n>0).sum(1)*8
    amended = exact+((n>0)&~contains).sum(1)*8+8
    eq(original,amended)
    eq(original,exact+np.array([128*int(t//128-4).bit_count() for t in q]))
    wins = {}
    for name in ['Age4','TrueOld','TrueNear','WrongOld','WrongNear']:
        z = a[name+'_scores']
        assert z.shape==(128,2,2) and np.isfinite(z).all() and z.max()<=0
        w = wins[name] = strict(z)
        r = s['results'][name]
        assert r['pairs']==w.sum() and r['first']==np.count_nonzero(a[name+'_first']==a['tgt'])
        left = z[:,0,0]-z[:,0,1]
        right = z[:,1,1]-z[:,1,0]
        effect = np.mean(np.stack([left,right]),axis=0)
        original = (left+z[:,1,1]-z[:,1,0])/2
        assert np.max(np.abs(effect-original))<1e-13
        assert r['positive']==(effect>0).sum() and r['median']==np.median(effect)
        if name=='Age4':
            continue
        src,virtual = a[name+'_source'],a[name+'_position']
        true = c-c%8
        displaced = true+np.where(true%128>=64,-64,64)
        eq(src,displaced if 'Wrong' in name else true)
        assert np.all(src//512==c//512) and np.all(src+7<q)
        eq(virtual,true+(15360 if 'Near' in name else 0))
        assert np.all(virtual+7<q)
        group = a[name+'_tokens']
        assert group.shape==(128,2,8)
        eq(group,a[('True' if 'True' in name else 'Wrong')+'Old_tokens'])
        if 'Wrong' in name:
            eq(group[:,0],group[:,1])
        else:
            eq(group[np.arange(128),:,c%8],a['cue_ids'])
            eq(group[:,0]!=group[:,1],np.arange(8)==c[:,None]%8)
        probs = a[name+'_attention']
        assert probs.shape==(128,2,4,4,8) and (probs>=0).all() and (probs.sum(-1)<=1.000001).all()
        peak = np.stack([p[:,:,:,j%8].max((1,2)) for p,j in zip(probs,c,strict=True)])
        assert r['peak']==peak.mean()
        assert r['group']==probs.sum(-1).reshape(256,-1).max(1).mean()
        assert r['gain']==ci(w-wins['Age4'])
    spell = np.array([bytes.fromhex(p).removeprefix(b' ') for p in pieces])
    same = (a['tgt']==a['cue_ids']).all(1)
    print('Same token ID, wins by ID agreement',same.sum(),wins['TrueNear'][same].sum(),
          wins['TrueNear'][~same].sum())
    for name in ('TrueNear','WrongNear'):
        tokens = a[name+'_tokens']
        ids = a[name+'_source']
        hit = (spell[tokens][:,:,:,None]==spell[a['tgt']][:,None,None,:]).any((1,2,3))
        crosses = (ids<a['insert']) & (ids+7>=a['insert'])
        print(name,'candidate overlaps',hit.sum(),'insertion crossings',crosses.sum())
    change = {}
    for age in ('Near','Old'):
        k = 'True'+age
        diff = change[age] = wins[k]-wins['Wrong'+age]
        assert s['results'][k]['over_wrong']==ci(diff)
        assert s['decision'][k]==judge(ci(wins[k]-wins['Age4']),ci(diff))
    assert s['effect']==ci(wins['TrueNear']-wins['TrueOld'])
    assert s['interaction']==ci(change['Near']-change['Old'])
    assert s['decision']['position']==judge(s['effect'],s['interaction'],True)
    print('Verified archives, cues, displaced groups, virtual slots, attention, paired forecasts and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
