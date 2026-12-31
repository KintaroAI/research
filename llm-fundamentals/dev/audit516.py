"""Independent CPU check of F516 positions, visibility, decisions and identities."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest

eq=np.testing.assert_array_equal


def audit(out,*paths):
    cfg=load(out/'setup.json')
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert cfg['baseline']==digest(out/'reference.npz') and r['raw']==digest(out/'outputs.npz')
    for k,h in cfg['code'].items():
        assert h==digest(HERE/(k+'.py'))
    a=dict(np.load(out/'outputs.npz'))
    old=np.load(paths[-2]/'outputs.npz')
    eq(a['chosen'],old['chosen'])
    eq(a['tgt'],old['tgt'])
    for k,z in np.load(out/'reference.npz').items():
        eq(a[k],z)
    sample=np.random.default_rng(5161).choice(384,(5000,384))
    for c in ['Gap','Lead']:
        p=c+'16384_'
        query=old['q']+15360
        cue=old['cue']+(0 if c=='Gap' else 15360)
        eq(query,a[c+'_q'])
        eq(cue,a[c+'_cue'])
        eq(a[c+'_ids'][:,0]!=a[c+'_ids'][:,1],np.arange(16384)==cue[:,None])
        hit={}
        for name in ['Age4','Group','Scan','GroupOld']:
            tag=c+name
            z=a[tag+'_scores']
            assert z.shape==(384,2,2) and np.isfinite(z).all()
            hit[name]=np.all(z.diagonal(axis1=1,axis2=2)>z[:,:,::-1].diagonal(axis1=1,axis2=2),1)
            row=r[c][name]
            assert hit[name].sum()==row['pairs']
            first=a[tag+'_first']==a['tgt']
            assert row['first']==first.sum() and row['both']==first.all(1).sum()
            assert row['same']==(hit[name]&hit['Age4']).sum()
            if name=='Age4':
                continue
            proposal=old[p+'positions'][old[p+('exact' if name=='Scan' else 'tree')]]
            src,dst,slot=a[tag+'_address'].T
            eq(src,proposal-proposal%8)
            eq(dst,src if name=='GroupOld' else query-128)
            assert (src+7<query).all() and (proposal<=query-512).all()
            match=(src<=cue)&(cue<src+8)
            assert row['hits']==match.sum() and row['used']==(hit[name]&match).sum()
            eq(slot<0,src>=query-query%128-512)
            work=np.diff(old[p+'borders']) if name=='Scan' else old[p+'work']
            assert row['work']==work.sum()
        for k,h in hit.items():
            delta=hit['Group'].astype(int)-h
            eq(r[c][k]['against'],[delta.sum(),*np.percentile(delta[sample].sum(1),[2.5,97.5])])
            assert r[c][k]['retained']==(hit['Group']&h).sum()
    g=r['Gap']
    safe=r['Lead']['Group']['same']>=.9*r['Lead']['Age4']['pairs']
    gains=[g[k]['against'] for k in ('Age4','GroupOld')]
    status='negative' if not safe or min(x[0] for x in gains)<30 else (
        'success' if all(x[1]>0 for x in gains) else 'inconclusive')
    assert status==r['decision']
    scan=g['Scan']
    assert r['efficient']==(scan['pairs']>0 and scan['retained']>=.8*scan['pairs']
                            and scan['work']>g['Group']['work'])
    print('Verified archived addresses, coverage, paired scores, decisions and first choices')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
