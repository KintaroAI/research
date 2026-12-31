"""F517. Recalculate permissions, expected probabilities and clustered decisions on CPU."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest

eq=np.testing.assert_array_equal


def audit(out,source,reader):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['raw']==digest(out/'outputs.npz')
    assert r['setup']==digest(out/'setup.json')
    cfg=load(out/'setup.json')
    for k,h in cfg['code'].items():
        assert h==digest(HERE/(k+'.py'))
    assert cfg['f452']==digest(source/'verified.json') and cfg['f516']==digest(reader/'verified.json')
    a=np.load(out/'outputs.npz')
    d=np.load(source/'outputs.npz')
    v=np.load(reader/'outputs.npz')
    draws=np.random.default_rng(5171).choice(192,(5000,192))
    def interval(x):
        sample=x[draws]+x[draws+192]
        return [int(x.sum()),*np.quantile(sample.sum(1),[.025,.975])]
    counts={}
    for c in ('Lead','Gap'):
        key=c+'16384_'
        ends=d[key+'ends']
        local=d[key+'local']
        near=np.array([np.max(local[l:u],initial=-2) for l,u in zip(ends,ends[1:])])
        far=d[key+'remote'][d[key+'tree']]
        p=1/(1+np.exp((near.astype(float)-far)/.07))
        p[np.diff(ends)==0]=1.
        np.testing.assert_allclose(a[c+'prob'],p,atol=1e-14,rtol=1e-13)
        hard=far>near
        eq(a[c+'hard'],hard)
        assert r[c]['accept']==int(hard.sum()) and abs(r[c]['weight']-p.mean())<1e-14
        near,far=(np.exp2(v[c+k+'_scores']) for k in ['Age4','Group'])
        hard=hard.astype(float)
        flags={'Local':np.zeros(384),'Group':np.ones(384),'Choose':hard,
               'Rotate':np.roll(hard,-192),'Blend':p,'Displaced':np.roll(p,-192),
               'Equal':np.full(384,.5)}
        scores={}
        for name,flag in flags.items():
            weight=flag[:,None,None]
            z=near*(1-weight)+far*weight
            np.testing.assert_allclose(z,np.exp2(a[c+name+'_scores']),rtol=1e-12,atol=1e-15)
            scores[name]=((z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])).astype(int)
            if name in ('Local','Group','Choose','Rotate'):
                first=np.where(flag[:,None],v[c+'Group_first'],v[c+'Age4_first'])==a['tgt']
                assert r[c][name]['first']==first.sum() and r[c][name]['both']==first.all(1).sum()
        for k,x in scores.items():
            assert r[c][k]['pairs']==x.sum()
            assert r[c][k]['same']==(x*scores['Local' if c=='Lead' else 'Group']).sum()
            eq(r[c][k]['gain'],interval(x-scores['Group']))
            counts[k]=counts.get(k,0)+x
    for k,rot in [('Choose','Rotate'),('Blend','Displaced')]:
        held=r['Lead'][k]['same']>=281 and r['Gap'][k]['same']>=80
        assert held==r[k]['retained']
        for label,ref,key,n in [('gain','Group','decision',10),('assigned',rot,'attribution',5)]:
            delta=interval(counts[k]-counts[ref])
            eq(r[k][label],delta)
            verdict='negative' if delta[0]<n or (label=='gain' and not held) else (
                'inconclusive' if delta[1]<=0 else 'success')
            assert r[k][key]==verdict
    print('Verified original probabilities, identity overlap, assignment controls and paired bootstrap')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
