"""F512. Independent CPU check of source prompts, candidate IDs, priors, coverage and grades."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest,stream
from subword_pairs import prepare

eq = np.testing.assert_array_equal


def slots(t):
    """Rebuild complete blocks in chronological order, independent of the live plan."""
    records = []
    boundary = t//128*128-512
    for i in range(0,boundary,128):
        amount = 128
        while records and records[-1][1]==amount:
            i,_ = records.pop()
            amount *= 2
        records.append((i,amount))
    pieces = [(i+j*size//16,i+(j+1)*size//16) for i,size in records for j in range(16)]
    assert pieces[-1][-1]==boundary
    return pieces,boundary


def test_score(z):
    assert z.shape==(128,2,2) and np.isfinite(z).all() and z.max()<=0
    return np.logical_and(z[:,0,0]>z[:,0,1],z[:,1,1]>z[:,1,0]).astype(int)


def band(a):
    d = np.random.default_rng(5121).choice(a,size=(5000,len(a)),replace=True)
    return [int(sum(a)),*np.quantile(d.sum(1),[.025,.975]).tolist()]


def verdict(v,req,ok=True):
    if not ok or any(x[0]<req for x in v):
        return 'negative'
    return 'success' if all(x[1]>0 for x in v) else 'inconclusive'


def audit(out,f257,cache,f228,f242,f258,f431,f435,f441,f444,f506):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['raw']==digest(out/'outputs.npz')
    assert r['setup']==digest(out/'setup.json')
    spec = HERE.parent/'tasks/00500-recsa-relocate.json'
    assert cfg['spec_sha256']==digest(spec) and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    assert not any(item['value'] for item in cfg['observations'])
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for n,f in zip((257,258,431,435,441,444,506),(f257,f258,f431,f435,f441,f444,f506),strict=True):
        assert digest(f/'verified.json')==cfg['f'+str(n)]==digest(f/'scores.json')
    assert digest(f435/'DenseLong-16384.pt')==cfg['checkpoint']
    a = dict(np.load(out/'outputs.npz'))
    data = np.load(f431/'predictions.npz')
    mentions = np.load(f441/'outputs.npz')
    tree = np.load(f444/'outputs.npz')
    reader = np.load(f506/'outputs.npz')
    rows,examples = prepare(f257,cache,f228,f242)
    assert rows==load(f258/'rows.json')
    eq(a['chosen'],data['chosen'])
    eq(a['tgt'],data['tgt'])
    text = stream(f257,'train')[:128*64512].reshape(128,64512)
    for c in ('Lead','Gap'):
        q,cue = a[c+'_q'],a[c+'_cue']
        eq(q,data['q']+15360)
        eq(cue,data['cue']+(15360 if c=='Lead' else 0))
        layout = [slots(int(t)) for t in q]
        for i,row in enumerate(a['chosen']):
            parts,boundary = layout[i]
            expected = np.array([(l,h-l) for l,h in parts])
            saved = a[c+'_ranges'][i]
            eq(saved[:len(parts)],expected)
            assert not saved[len(parts):].any()
            prior = a[c+'_prior'][i]
            np.testing.assert_allclose(prior[:len(parts)],8.,rtol=1e-6)
            assert not prior[len(parts):].any()
            assert int(saved[:,1].sum())==boundary
            source = examples[row,:,0]
            cut = 0 if c=='Lead' else data['insert'][i]
            prompt = np.concatenate((source[:,:cut],np.tile(text[i,:15360],(2,1)),source[:,cut:]),1)
            eq(prompt,a[c+'_ids'][i])
            eq(np.flatnonzero(prompt[0]!=prompt[1]),[cue[i]])
            eq(a['tgt'][i],examples[row,0,:,data['q'][i]+1])
        scores = {k:test_score(a[c+k+'_scores']) for k in ('Age4','Time','Group','GroupOld','Scan','Shuffle')}
        w = scores['Age4']
        eq(w,test_score(reader['Age4'+c+'scores']))
        assert w.sum()==(83 if c=='Lead' else 0)
        assert abs(a[c+'Age4_scores']-reader['Age4'+c+'scores']).max()<=.25
        assert (a[c+'Age4_first']!=reader['Age4'+c+'first']).sum()<=2
        name = c+'16384_'
        for k,x in scores.items():
            row,p = r[c][k],c+k
            match = a[p+'_first']==a['tgt']
            assert row['first']==match.sum() and row['both']==match.all(1).sum()
            assert row['wins']==sum(x) and row['same']==sum(w*x)
            assert row['gain']==band(x-w) and row['against']==band(scores['Group']-x)
            if k=='Age4':
                continue
            idx = name+('Group' if k=='GroupOld' else k)
            if k=='Scan':
                ranking = mentions[name+'Learned_index']
                costs = np.diff(mentions[name+'borders'])
            else:
                ranking,costs = tree[idx+'_index'],tree[idx+'_cost']
            pos = mentions[name+'positions'][ranking[:,0]]
            eq(a[p+'_proposal'],pos)
            eq(a[p+'_cost'],costs)
            good = (pos//8==cue//8)
            assert row['hits']==sum(good) and row['solved']==x[good].sum()
            assert row['work']==costs.sum()
            probs = a[p+'_weights']
            assert np.isfinite(probs).all() and probs.min()>=0 and probs.sum(-1).max()<=1.00001
            count = 0
            for i,(parts,boundary) in enumerate(layout):
                s,d,j = a[p+'_address'][i]
                assert s%8==0 and s<=pos[i]<s+8 and pos[i]<=q[i]-512
                assert d==(s if k=='GroupOld' else q[i]-256) and d+7<q[i]
                if s>=boundary:
                    assert j==-1 and not probs[i].any()
                    for field in ('_scores','_first'):
                        eq(a[p+field][i],a[c+'Age4'+field][i])
                else:
                    assert 0<=j<len(parts) and parts[j][0]<=s and s+8<=parts[j][1]
                    # Remove one mean, add eight unit-mass leaves and keep the complete band.
                    prior = a[c+'_prior'][i]
                    restored = np.delete(prior,j).sum()+8+(q[i]-boundary+1)
                    np.testing.assert_allclose(restored,prior.sum()+q[i]-boundary+1,rtol=1e-6)
                    count += 1
            assert row['active']==count
    g,l = r['Gap'],r['Lead']
    assert g['Group']['hits']==32 and g['Scan']['hits']==42
    assert r['primary']==verdict([g[k]['against'] for k in ('Age4','GroupOld')],10,l['Group']['same']>=75)
    assert r['grouping']==verdict([g[k]['against'] for k in ('Shuffle','Time')],1)
    print('Audited all prompts, search addresses, widths, fallback, scores, overlaps and decisions.')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
