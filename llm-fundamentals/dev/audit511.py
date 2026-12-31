"""F511. Independent CPU check of both assignments, virtual ages and paired scores."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,digest,load

eq = np.testing.assert_array_equal


def interval(v):
    draws = np.random.default_rng(5111).choice(len(v),(5000,len(v)),replace=True)
    return [int(np.sum(v)),*np.percentile(np.sum(v[draws],1),[2.5,97.5]).tolist()]


def recount(a,r,n,ages):
    cue,pos = a['cue'],a['q']
    assert cue.shape==pos.shape==(n,) and (cue<a['insert']).all() and (a['insert']<=pos-15360).all()
    lo = cue-cue%8
    eq(a['True_source'],lo)
    eq(a['Wrong_source'],lo+np.where(lo%128<64,64,-64))
    assert ((lo//512)==(a['Wrong_source']//512)).all() and np.max(cue)<8192
    assert np.all(pos//128-4>=64)
    wins = {}
    for name in ['Age4','TrueNear']+[s+str(j) for j in ages for s in ['True','Wrong']]:
        scores = a[name+'_scores']
        assert scores.shape==(n,2,2) and np.isfinite(scores).all() and scores.max()<=0
        aa,ab,ba,bb = scores.reshape(n,4).T
        wins[name] = np.logical_and(aa>ab,bb>ba).astype(int)
        row = r['rows'][name]
        assert row['pairs']==wins[name].sum()
        assert row['first']==np.count_nonzero(a[name+'_first']==a['tgt'])
        if name!='Age4':
            assert row['gain']==interval(wins[name]-wins['Age4'])
            assert row['over_near']==interval(wins[name]-wins['TrueNear'])
            assert row['same']==np.count_nonzero(wins[name]*wins['TrueNear'])
            p = a[name+'_attention']
            assert p.shape==(n,2,4,4,8) and (p>=0).all() and (p.sum(-1)<=1.000001).all()
            peak = np.stack([b[:,:,:,j%8].max((1,2)) for b,j in zip(p,cue,strict=True)])
            assert row['peak']==peak.mean()
    total = int(wins['TrueNear'].sum())
    if n==384:
        assert total>=120 and total-wins['Age4'].sum()>=90
    for age in ages:
        assert np.all(pos-age>=0) and np.all(pos-age+7<pos)
        key = 'True'+str(age)
        row = r['rows'][key]
        assert row['over_wrong']==interval(wins[key]-wins['Wrong'+str(age)])
        d = r['decision'][str(age)]
        good = all(row[k][0]>=(30 if n==384 else 10) for k in ('gain','over_wrong'))
        sure = all(row[k][1]>0 for k in ('gain','over_wrong'))
        assert d['access']==('negative' if not good else 'success' if sure else 'inconclusive')
        assert d['retention']==('success' if row['same']>=int(np.ceil(.8*total)) else 'negative')


def audit(out,*parents):
    cfg = load(out/'setup.json')
    spec = HERE.parent/'tasks/00499-recsa-fixedage.json'
    assert digest(spec)==cfg['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    archived = dict(zip([257,415,423,420,431,433,435,480,492,503,505,506,510,452,494],parents,strict=True))
    for num,path in archived.items():
        assert digest(path/'verified.json')==cfg['f'+str(num)]
        assert load(path/'verified.json')==load(path/'scores.json')
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['raw']==digest(out/'outputs.npz')
    assert r['setup']==digest(out/'setup.json') and cfg['controls']==digest(out/'controls.npz')
    raw = dict(np.load(out/'outputs.npz'))
    with np.load(out/'controls.npz') as prior:
        for key,value in prior.items():
            eq(raw[key],value)
    eq(np.sort(np.r_[raw['original_chosen'],raw['other_chosen']]),np.arange(512))
    pieces = np.array([bytes.fromhex(x).removeprefix(b' ') for x in load(archived[257]/'pieces.json')])
    for label,n,ages in [('original',128,[128,256,512,1024]),('other',384,[256])]:
        a = {k[len(label)+1:]:x for k,x in raw.items() if k.startswith(label+'_')}
        eq(pieces[a['cue_ids']],pieces[a['tgt']])
        if n==128:
            with np.load(archived[510]/'outputs.npz') as src:
                for k in ('chosen','q','cue','tgt','insert','cue_ids','Age4_scores','Age4_first',
                          'TrueNear_scores','TrueNear_first','TrueNear_attention'):
                    eq(a[k],src[k])
        else:
            with np.load(archived[452]/'outputs.npz') as src:
                for k in ('chosen','cue','tgt','insert'):
                    eq(a[k],src[k])
                eq(a['q'],src['q']+15360)
                eq(a['cue_ids'],src['ids'][np.arange(n),:,a['cue']])
            with np.load(archived[494]/'outputs.npz') as src:
                eq(a['chosen'],src['chosen'])
                eq(a['q'],src['Gap_q']+12288)
        recount(a,r[label],n,ages)
    assert r['confirmed']==all(r[k]['decision']['256']==dict(access='success',retention='success')
                               for k in ('original','other'))
    print('Verified assignments, temporal offsets, references, access and retained identities on both panels')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
