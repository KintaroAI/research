"""F508. Independent checks on the width confirmation, held identities and leaf addresses."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest,stream
from audit504 import budget

eq = np.testing.assert_array_equal


def win(z):
    return np.logical_and(z[:,0,0]>z[:,0,1],z[:,1,1]>z[:,1,0]).astype(int)


def ci(z):
    draw = np.random.default_rng(5081).choice(len(z),(5000,len(z)),replace=True)
    return [float(z.mean()),*np.percentile(z[draw].mean(1),[2.5,97.5]).tolist()]


def grade(label,point,bound):
    assert label==('negative' if not point else 'success' if bound else 'inconclusive')


def audit(out,f257,*folders):
    setup,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    spec = HERE.parent/'tasks/00496-recsa-width.json'
    assert setup['spec_sha256']==digest(spec) and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for k,v in setup['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for n,f in zip([257,415,423,420,431,433,435,496,499,452,498,504],[f257,*folders],strict=True):
        assert setup['f'+str(n)]==digest(f/'verified.json') and load(f/'verified.json')==load(f/'scores.json')
    assert r['raw']==digest(out/'outputs.npz')
    a = dict(np.load(out/'outputs.npz'))
    prior = np.load(folders[-1]/'outputs.npz')
    prompts = np.load(folders[-3]/'outputs.npz')
    eq(np.sort(np.r_[a['chosen'],prior['chosen']]),np.arange(512))
    for k in ('chosen','tgt'):
        eq(a[k],prompts[k])
    for k in ('cue','q'):
        eq(a[k],prompts[k]+3072)
    eq(a['prompts'][:,:,3072:],prompts['ids'])
    for j in range(2):
        eq(a['prompts'][:,j,:3072],prompts['text'][:,:3072])
    words = np.load(folders[-2]/'report.npz')
    eq(a['target'].ravel(),stream(f257,'report')[17*4096+1:81*4096+1])
    eq(a['Full_bits'],words['legacy'][0])
    eq(a['Full_choice'],words['choice'][0])
    full = win(a['Full_scores'])
    assert full.sum()>=192
    for name in ('Full','Search8','Search16','Recent16'):
        b,z = a[name+'_bits'],a[name+'_scores']
        assert z.shape==(384,2,2) and b.shape==(64,4096) and z.max()<=0 and b.min()>=0
        w = win(z)
        both = int((full*w).sum())
        selected = (a[name+'_choice']==a['target']).astype(int)
        row = r['rows'][name]
        assert row['correct']==selected.sum() and row['bits']==b.mean()
        assert row['first']==(a[name+'_first']==a['tgt']).sum() and row['pairs']==w.sum()
        assert row['held']==both and row['lost']==full.sum()-both
        assert row['overlap']==ci(np.where(w==1,full,-9*full)*384)
        assert row['extra']==ci((b-a['Full_bits']).mean(1))
        assert row['error']==ci(((a['Full_choice']==a['target'])-selected).mean(1))
        point = both*10>=full.sum()*9 and row['extra'][0]<.02 and row['error'][0]<.005
        bound = row['extra'][2]<.02 and row['error'][2]<.005
        grade(r['checks'][name]['standard'],point,bound)
        grade(r['checks'][name]['strict'],point,bound and row['overlap'][1]>0)
        if name=='Full':
            continue
        cost = budget(8 if name=='Search8' else 16)
        for layer in a[name+'_work']:
            eq(cost,layer)
        leaves = a[name+'_leaves']
        for i,q in enumerate(a['q']):
            slots = leaves[i].reshape(32,-1)
            count = cost[q,2,1]
            assert (slots[:,count:]==-1).all()
            found = slots[:,:count]
            assert np.all(found[:,-1]==q) and np.all(found>=0) and (np.diff(found)>0).all()
            assert (found[:,::8]%8==0).all()
            for j in range(1,8):
                assert (found[:,j::8]==found[:,:count-j:8]+j).all()
            if name=='Recent16':
                assert (found==np.arange(q-count+1,q+1)).all()
        assert row['both']==sum(all(c in view for view in pair) for c,pair in zip(a['cue'],leaves,strict=True))
    assert r['dist']==ci(384*(win(a['Search16_scores'])-win(a['Recent16_scores'])))
    assert r['extra']==ci((a['Search16_bits']-a['Recent16_bits']).mean(1))
    assert r['gain']==ci((a['Search8_bits']-a['Search16_bits']).mean(1))
    s = r['checks']['Search16']['standard']
    grade(r['content'],s!='negative' and r['dist'][0]>=20 and r['extra'][0]<.02,
          s=='success' and r['dist'][1]>0 and r['extra'][2]<.02)
    grade(r['width'],r['gain'][0]>=.01 and r['rows']['Search16']['held']>=r['rows']['Search8']['held'],
          r['gain'][1]>0)
    print('Verified every assignment, answer, interval, decision and budget at 4K')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
