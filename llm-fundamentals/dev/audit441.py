"""CPU recount of eligibility, ranked addresses and causal answers for F441."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load


def audit(out,f257,*prior):
    info = load(out/'verified.json')
    setup = load(out/'setup.json')
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    assert info['raw']==digest(out/'outputs.npz') and info['training']['log']==digest(out/'train.npz')
    trace = np.load(out/'train.npz')
    rng = np.random.default_rng(4411)
    for epoch in trace['rows'].reshape(8,-1):
        np.testing.assert_array_equal(epoch,rng.permutation(131072))
    assert np.isfinite(trace['history']).all() and trace['history'].shape==(8192,2)
    assert trace['validation'][2]>.05
    assert setup['pairs']==digest(out/'pairs.npz')
    lex = dict(np.load(out/'pairs.npz'))
    raw = dict(np.load(out/'outputs.npz'))
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    left,right = lex['pairs'].T
    assert left.min()>=15000000 and len(left)==135168 and np.all(np.diff(right)>0)
    assert (right-left).min()>=58 and (right-left).max()<=368
    word = lex['labels'][train[left]]
    assert word.min()>0 and np.array_equal(word,lex['labels'][train[right]])
    assert np.all(lex['complete'][train[left+1]]) and np.all(lex['complete'][train[right+1]])
    for j in np.linspace(0,len(left)-1,128,dtype=int):
        ids = train[left[j]+1:right[j]]
        assert not np.any(lex['both'][ids]) and not np.any(lex['end'][ids[:-1]]&lex['start'][ids[1:]])
        assert not np.any((lex['labels'][ids]==word[j])&lex['complete'][train[left[j]+2:right[j]+1]])
    assert setup['f438']==digest(prior[-1]/'verified.json')
    saved = np.load(prior[-1]/'outputs.npz')
    draws = np.random.default_rng(4412).integers(128,size=(5000,128))
    for name in ['Gap4096','Lead4096','Gap16384','Lead16384']:
        group = info[name]
        fields = {k[len(name)+1:]:v for k,v in raw.items() if k.startswith(name+'_')}
        bounds,addr,cue = fields['borders'],fields['positions'],fields['cue']
        assert bounds[0]==0 and bounds[-1]==len(addr)
        q = fields['q']
        assert np.all(addr>=24) and np.all(addr<=np.repeat(q-512,np.diff(bounds)))
        for a,b in zip(bounds[:-1],bounds[1:]):
            assert b>a and np.all(np.diff(addr[a:b])>0)
        for k in ['views','query']:
            assert not lex['labels'][fields[k][fields[k]<10000]].any()
        wins = {}
        for arm in ('Score','Exact','Learned','Bag','Mean','Shift'):
            ref = arm in ('Score','Exact')
            scores = saved[f'{name}_{arm}_scores'] if ref else fields[arm+'_scores']
            win = (scores[:,0,0]>scores[:,0,1])&(scores[:,1,1]>scores[:,1,0])
            wins[arm] = win.astype(int)
            assert win.sum()==group[arm]['wins']
            if ref:
                continue
            idx = fields[arm+'_index']
            for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
                if arm=='Shift':
                    source = fields['Learned_index'][i]
                    want = a+(source[source>=0]-a+(b-a)//2)%(b-a)
                else:
                    want = np.lexsort((np.arange(a,b),-fields[arm+'_rank'][a:b]))[:8]+a
                assert np.array_equal(want,idx[i,:len(want)]) and np.all(idx[i,len(want):]==-1)
            correct = (addr[idx]//8==cue[:,None]//8)&(idx>=0)
            assert correct[:,0].sum()==group[arm]['top'] and correct.any(1).sum()==group[arm]['eight']
            assert (addr[idx[:,0]]==cue).sum()==group[arm]['exact']
            assert (correct[:,0]&win).sum()==group[arm]['solved_top']
            parents = fields[arm+'_parents']
            assert (parents==addr[idx[:,0],None,None,None,None]//8).any(-1).all()
            assert (parents==cue[:,None,None,None,None]//8).reshape(256,-1).any(1).sum()==group[arm]['exposed']
            assert (fields[arm+'_coverage']==q[:,None,None,None]+1).all()
            np.testing.assert_array_equal(fields[arm+'_work'],saved[name+'_Score_work'])
        for k,values in group['change'].items():
            delta = wins['Learned']-wins[k]
            np.testing.assert_allclose([delta.sum(),*np.quantile(delta[draws].sum(1),[.025,.975])],values)
    gap,lead = info['Gap4096'],info['Lead4096']
    kept = 10*lead['Learned']['wins']>=9*lead['Score']['wins'] and gap['Learned']['wins']>=15
    for label,refs,required in [('access',['Score','Shift'],10),('learned',['Mean','Bag'],5)]:
        need = np.min([gap['change'][k] for k in refs],0)
        valid = need[0]>=required and (kept or label=='learned')
        assert info['decision'][label]==('negative' if not valid else 'success' if need[1]>0 else 'inconclusive')
    print('CPU checked train pairs, candidate ranks, actual openings, forecasts, changes and decisions.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
