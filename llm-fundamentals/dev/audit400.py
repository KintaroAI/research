"""F400. CPU recount of chronological reads, probability mixtures and paired tests."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

eq=np.testing.assert_array_equal


def main(out,root):
    cfg=load(out/'setup.json')
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    assert digest(out/'reads.npz')==r['raw']['reads']
    with np.load(out/'reads.npz') as z:a=dict(z)
    src=root/'exp_00325/001_suffix'
    assert digest(src/'verified.json')==cfg['f325']
    assert digest(src/'panel.npz')==load(src/'source.json')['panel']
    with np.load(src/'panel.npz') as z:
        x=z['context'][np.arange(408)%136>=8]
    diff=x[:,0]!=x[:,1]
    eq(diff.sum(1),np.ones(384))
    eq(a['cue'],diff.argmax(1))
    home=a['home']
    group=diff.argmax(1)//64
    idx=np.arange(len(x))
    target=home[idx,group]
    eq(home[:,1:],home[:,:2]+1)
    eq(np.sort(home[:,0]//64),idx)
    eq(np.sort(a['address']),np.arange(24576))
    eq(np.sort(np.r_[a['filler'],home.ravel()]),np.arange(24576))
    eq(np.bincount(group),[128]*3)
    def counts(b):return np.bincount(group,weights=b,minlength=3)[::-1].astype(int)
    def wins(s):return np.all(np.diff(s,axis=2).squeeze(2)*[-1,1]>0,axis=1)
    def contrast(first,other,effect):
        values=first.astype(int)-other
        rng=np.random.default_rng(4002)
        totals=sum(values[g][rng.integers(128,size=(5000,128))].sum(1)
                   for g in [np.where(group==k)[0] for k in range(3)])
        ci=np.percentile(totals/384,[2.5,97.5])
        np.testing.assert_allclose(ci,effect['ci'],atol=1e-14,rtol=0)
        assert values.mean()==effect['mean']
    for name in ('Full','Suffix','Located','Recent'):
        f=src/('results-'+name+'.npz')
        assert digest(f)==load(src/'verified.json')['raw']['results-'+name]
        eq(a[name],np.load(f)['names'])
        eq(counts(wins(a[name])),r['result'][name])
    suffix=np.exp2(a['Suffix'])
    eq(suffix[:,0],suffix[:,1])
    store={}
    for name in ('Tree','Rare'):
        row=r['result'][name]
        t=a[name+'AnchorTime']
        ok=a[name+'Accept']
        rank=a[name+'observed'].sum(-1).argmin(-1)
        eq(rank,a[name+'rank'])
        eq(np.take_along_axis(a[name+'Top'],rank[:,:,None],axis=2)[:,:,0],t)
        eq((t[0]!=t[1]).sum(),row['changed'])
        eq(counts(ok[0]),row['accepted'])
        eq(counts((a[name+'Top'][0]==target[:,None]).any(1)),row['available'])
        eq((t[0]<2).sum(),row['padded'])
        eq([counts(t[0]==home[:,i]) for i in [2,1,0]],row['slots'])
        found={}
        for mode in ('Anchor','Walk','Reverse','Unrelated'):
            paths=a[name+mode+'Path']
            eq(paths[:,:,-1],t)
            if mode=='Walk':eq(paths,t[:,:,None]+[-2,-1,0])
            if mode=='Reverse':eq(paths,t[:,:,None]+[-1,-2,0])
            if mode=='Unrelated':
                assert np.isin(paths[:,:,:2],a['filler']).all()
                assert np.all(np.diff(np.sort(paths,axis=-1),axis=-1)>0)
            reached=(paths==target[None,:,None]).any(2)
            eq(counts(reached[0]),row[mode]['found'])
            logits=np.exp2(a[name+mode])
            eq(logits[:,:,0][~reached],logits[:,:,1][~reached])
            for rule,weight in [('Hard',ok),('Force',np.ones_like(ok)),('Soft',(1+11*ok)/16)]:
                w=weight[:,:,None,None].astype(float)
                y=logits*w+suffix*(1-w)
                fixed=wins(y[0])
                live=wins(np.stack([y[a['coins']^k,idx,k] for k in range(2)],axis=1))
                eq(counts(fixed),row[mode][rule])
                eq(counts(live),row[mode][rule+'Live'])
                if rule=='Soft':found[mode]=fixed
        test=r['tests'][name]
        for tag,s in test['changes'].items():contrast(found['Walk'],found[tag],s)
        store[name]=found['Walk']
        changes=[test['changes'][tag] for tag in ('Anchor','Unrelated')]
        passed=store[name].sum()>=77 and min(v['mean'] for v in changes)>=.05
        precise=min(v['ci'][0] for v in changes)>0
        assert test['decision']==('negative' if not passed else 'success' if precise else 'inconclusive')
    contrast(store['Tree'],store['Rare'],r['tree_vs_rare'])
    assert r['decision']==r['tests']['Tree']['decision']
    print('CPU confirmed hits, edit responses, mixtures, intervals and decisions')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
