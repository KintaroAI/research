"""F506. Recount the exact partition of the prefix and all decision criteria on CPU."""
import sys
from pathlib import Path
import numpy as np
from subword_common import HERE,digest,load,stream

eq = np.testing.assert_array_equal


def interval(x):
    samples = np.random.default_rng(5051).choice(len(x),(5000,len(x)),replace=True)
    return [float(x.mean()),*np.percentile(x[samples].mean(1),[2.5,97.5]).tolist()]


def strict(z):
    return np.logical_and(z[:,0,0]>z[:,0,1],z[:,1,1]>z[:,1,0]).astype(int)


def confirm(test,point,bound):
    assert test==('negative' if not point else 'success' if bound else 'inconclusive')


def partitions(rows,n,h):
    assert rows.shape==((n//128),16*((n//128).bit_length()-1),3)
    for j,row in enumerate(rows):
        at = 0
        for start,size,idx in row:
            if size==0:
                assert idx==start==0
                continue
            assert start==at and start%size==0 and size>=8 and int(size).bit_count()==1
            offset = sum(n//2**i for i in range(3,int(size).bit_length()-1))
            assert idx==offset+start//size
            at += size
        assert (row[:,1]>0).sum()==16*max(0,j-h).bit_count()
        assert at==max(0,j-h)*128
        eq(at+min(j,h)*128+np.arange(1,129),np.arange(128*j+1,128*j+129))


def audit(out,f257,*folders):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    spec = HERE.parent/'tasks/00494-recsa-aging.json'
    assert cfg['spec_sha256']==digest(spec) and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for n,path in zip([257,415,423,420,431,433,435,480,492,503,505],[f257,*folders],strict=True):
        assert digest(path/'verified.json')==cfg['f'+str(n)] and load(path/'verified.json')==load(path/'scores.json')
    assert r['raw']==digest(out/'outputs.npz')
    a = dict(np.load(out/'outputs.npz'))
    anchor = np.load(folders[-2]/'outputs.npz')
    eq(a['reference'],anchor['Lead4k'])
    eq(a['tgt'],anchor['tgt'])
    full = strict(a['reference'])
    assert full.sum()==78
    seq = stream(f257,'report')
    with np.load(folders[-1]/'outputs.npz') as old:
        for k in old.files:
            for stem in ['Local','Both']:
                if k.startswith(stem):
                    eq(old[k],a[stem+'1'+k[len(stem):]])
    with np.load(folders[-3]/'outputs.npz') as baseline:
        for n,step in [(16384,1),(65536,4)]:
            idx = np.arange(step-1,28,step)
            k = str(n)
            eq(a[k+'target'],np.stack([seq[end-511:end+1] for end in (idx+2)*65536]))
            eq(a[k+'base'],baseline['DenseLong4096choice'][idx])
            eq(a[k+'reset'],baseline['DenseLong4096'][idx])
            partitions(a[k+'layout'],n,1)
            partitions(a[k+'wide'],n,4)
    for name in ['Local1','Both1','Age1','Local4','Both4','Age4']:
        short = 'Local'+name[-1]
        row = r['results'][name]
        for k in ['16384','65536']:
            t = row[k]
            b,c = a[name+k+'bits'],a[name+k+'choice']
            assert b.shape==c.shape==a[k+'target'].shape and b.min()>=0 and b.mean()==t['bits']
            chosen = c==a[k+'target']
            assert t['correct']==chosen.sum() and t['changed']==(c!=a[short+k+'choice']).sum()
            assert t['extra']==interval((b-a[k+'reset']).mean(1))
            assert t['local']==interval((b-a[short+k+'bits']).mean(1))
            assert t['error']==interval(((a[k+'base']==a[k+'target']).astype(float)-chosen).mean(1))
        for k in ['Lead','Gap']:
            t = row[k]
            for field in ['cue','q']:
                eq(a[name+k+field],anchor['Original_'+k+'_'+field])
            z,c = a[name+k+'scores'],a[name+k+'first']
            assert z.shape==(128,2,2) and np.isfinite(z).all() and z.max()<=0
            win = strict(z)
            assert t['pairs']==win.sum() and t['first']==(c==a['tgt']).sum()
            assert t['changed']==(c!=a[short+k+'first']).sum()
            assert t['gain']==interval((win-strict(a[short+k+'scores']))*128)
            if k=='Lead':
                assert t['same']==(win*full).sum()
            elif name==short:
                eq(z[:,0],z[:,1])
        cost,err,local = (row['16384'][k] for k in ('extra','error','local'))
        decision = r['decision'][name]
        confirm(decision['preserve'],cost[0]<.03 and err[0]<.005 and row['Lead']['same']>=71,
                cost[2]<.03 and err[2]<.005)
        confirm(decision['utility'],local[0]<.01 and row['Lead']['gain'][0]>=5,
                local[2]<.01 and row['Lead']['gain'][1]>0)
        confirm(decision['distance'],row['Gap']['pairs']>=5,row['Gap']['gain'][1]>0)
    for size in ['1','4']:
        key,base = 'Age'+size,'Both'+size
        wins = strict(a[key+'Leadscores'])
        before = strict(a[base+'Leadscores'])
        gain = interval((a[base+'16384bits']-a[key+'16384bits']).mean(axis=1))
        extra = r['results'][key]['16384']['extra']
        q = r['mechanism'][key]
        assert q['same']==np.count_nonzero(wins*before) and q['total']==before.sum()
        assert q['saved']==gain
        confirm(q['decision'],gain[0]>=.03 and extra[0]<.03 and 10*q['same']>=9*q['total'],
                gain[1]>0 and extra[2]<.03)
    print('Verified old controls, bands, coverage, original targets and all six comparisons')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
