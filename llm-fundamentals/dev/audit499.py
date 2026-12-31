"""Independent F499 check on CPU. Reconstruct histories, work and paired decisions."""
import sys
from pathlib import Path
import numpy as np
from subword_common import HERE,load,digest,stream

same = np.testing.assert_array_equal


def interval(a):
    n = len(a)
    draws = np.random.default_rng(4991).choice(n,(5000,n),replace=True)
    return [float(np.mean(a)),*np.percentile(np.mean(a[draws],1),[2.5,97.5]).tolist()]


def audit(out,f257,*prev):
    cfg = load(out/'setup.json')
    for code,value in cfg['code'].items():
        assert digest(HERE/(code+'.py'))==value
    spec = HERE.parent/'tasks/00487-recsa-swap.json'
    assert digest(spec)==cfg['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for n,path in zip([257,415,423,420,431,433,435,496],[f257,*prev],strict=True):
        assert cfg['f'+str(n)]==digest(path/'verified.json')
        assert load(path/'verified.json')==load(path/'scores.json')
    s = load(out/'scores.json')
    assert s==load(out/'verified.json') and s['raw']==digest(out/'outputs.npz')
    assert s['setup']==digest(out/'setup.json')
    a = dict(np.load(out/'outputs.npz'))
    reference = np.load(prev[-1]/'outputs.npz')
    for label in ('Full_bits','Full_choice','target'):
        same(a[label],reference[label])
    same(a['target'].ravel(),stream(f257,'report')[1:65537])
    prior = np.load(prev[3]/'predictions.npz')
    for label in ['chosen','tgt']:
        same(a[label],prior[label])
    for label in ['cue','q']:
        same(a[label],prior[label]+3072)
    ids = a['prompts']
    src = stream(f257,'train')[:128*(65536-1024)].reshape(128,-1)
    for edit in [0,1]:
        same(ids[:,edit,:3072],src[:,:3072])
    same(ids[:,0]!=ids[:,1],np.arange(4096)==a['cue'][:,None])
    assert (a['cue']<a['q']).all() and (a['q']<4096).all()
    # At each layer current group and seven complete groups open if available.
    t = np.arange(1,4097)
    top = (t+63)//64
    mid = (t+7)//8 - np.maximum(top-8,0)*8
    low = t-(t+7)//8*8+np.minimum((t+7)//8,8)*8
    work = np.stack([top,np.maximum(top-8,0),mid,np.maximum(mid-8,0),low,low],1).reshape(-1,3,2)
    same(work[:,:,1]@[64,8,1],t)
    same(work[-1],[[64,56],[64,56],[64,64]])
    wins,right = {},{}
    for name in ('Full','Rank','RankCount','Absolute','AbsoluteCount','Pooled','Adapted'):
        z = a[name+'_scores']
        assert z.shape==(128,2,2) and np.isfinite(z).all() and z.max()<=0
        wins[name] = np.all(np.stack([z[:,0,0]-z[:,0,1],z[:,1,1]-z[:,1,0]])>0,0).astype(int)
        assert a[name+'_choice'].shape==a[name+'_bits'].shape==(16,4096)
        right[name] = (a[name+'_choice']==a['target']).astype(int)
        r = s['summary'][name]
        assert r['pairs']==wins[name].sum() and r['correct']==right[name].sum()
        assert r['first']==np.count_nonzero(a[name+'_first']==a['tgt'])
        assert r['bits']==a[name+'_bits'].mean() and a[name+'_bits'].min()>=0
        if name=='Full':
            assert r['pairs']==cfg['wins']>=64
            continue
        for layer in range(4):
            same(a[name+'_work'][layer],work)
        for base in (['Full'] if name=='Rank' else ['Full','Rank']):
            bits = interval(np.mean(a[name+'_bits']-a[base+'_bits'],1))
            err = interval(np.mean(right[base]-right[name],1))
            assert r[base]==dict(wins=interval(128*(wins[name]-wins[base])),bits=bits,error=err,
                                 changed=int((a[name+'_choice']!=a[base+'_choice']).sum()),
                                 kept=int((wins[name]*wins[base]).sum()))
            enough = 10*wins[name].sum()>=9*wins[base].sum()
            if base=='Full':
                point = bits[0]<.02 and err[0]<.005
                bound = bits[2]<.02 and err[2]<.005
                label = s['replacement'][name]
            elif name=='AbsoluteCount':
                point,bound,label = bits[0]<=-.05,bits[2]<0,s['primary']
            else:
                continue
            assert label==('negative' if not enough or not point else 'success' if bound else 'inconclusive')
    print('Verified F499 sources, 128 pairs, 65,536 targets, work, intervals and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
