"""F536. Independent group membership, fixed-beam scoring and paired checks."""
from pathlib import Path
import sys
import numpy as np
from recsa_partition import levels
from subword_common import HERE,digest,load

eq=np.testing.assert_array_equal


def training(base,out,res,r):
    f=base/'exp_00522/001_rerank'
    assert digest(f/'lists.npz')==load(f/'verified.json')['lists']
    with np.load(f/'lists.npz') as src:
        h,k=src['h'],src['bank'][:69632]
        eq(h.shape,(69632,128))
    rng=np.random.default_rng(5361)
    banks=np.r_[rng.permutation(65536),rng.permutation(4096)+65536].reshape(-1,512)
    eq(r['Random'].reshape(-1,512),banks)
    for bank,z in zip(banks,r['Cluster'].reshape(-1,512)):
        eq(bank[levels(k[bank],'Group',0)[1]],z)
    for name,info in res['training'].items():
        groups=r[name]
        eq(np.sort(groups.ravel()),np.arange(len(h)))
        assert np.all(groups[:8192]<65536) and np.all(groups[8192:]>=65536)
        directory=out/name
        for j,sha in zip([512,2048,4096],info['weights'],strict=True):
            assert digest(directory/f'joint-{j}.pt')==sha
        assert digest(directory/'training.npz')==info['log']
        with np.load(directory/'training.npz') as f:
            eq(f['levels'],info['validation'])
            assert f['history'].shape==(4096,2) and np.isfinite(f['history']).all()
            assert np.isfinite(f['levels']).all() and f['levels'][1,1]>=.10
            assert [512,2048,4096][f['levels'][1:,0].argmin()]==info['checkpoint']
        held=groups[8192:]
        dot=np.einsum('bik,bjk->bij',h[held],k[held])
        assert (dot.argmax(2)==np.arange(8)).mean()==info['validation'][0][1]


def check(a,b,samples):
    e,l=(a.astype(int)-b).reshape(-1,2).T
    def stat(z):
        return [z.sum(),*np.quantile(z[samples].sum(1),[.025,.975])]
    return dict(total=stat(e+l),early=stat(e),later=stat(l),difference=stat(e-l))


def main(out,base):
    info=load(out/'setup.json')
    res=load(out/'verified.json')
    assert res==load(out/'scores.json') and digest(out/'setup.json')==res['setup']
    assert digest(out/'outputs.npz')==res['raw']
    for k,v in info['code'].items():
        assert digest(HERE/(k+'.py'))==v
    spec=HERE.parent/'tasks/00524-recsa-reciprocal.json'
    assert digest(spec)==info['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    r=dict(np.load(out/'outputs.npz'))
    training(base,out,res,r)
    sources={}
    for n,tag in [(528,'openings'),(533,'branchread')]:
        path=base/f'exp_{n:05d}/001_{tag}'
        assert digest(path/'verified.json')==info[f'f{n}']
        assert digest(path/'outputs.npz')==load(path/'verified.json')['raw']
        sources[n]=np.load(path/'outputs.npz')
    p,f=sources[528],sources[533]
    ids=f['ResidualRaw_idx']
    eq(r['candidates'],ids)
    eq((np.arange(384)+192)%384,r['swap'])
    eq(p['value'][ids],r['prior'])
    dot=np.einsum('ij,ikj->ik',p['Hard_queries'],p['Hard_keys'][ids],dtype='d')
    np.testing.assert_allclose(dot,r['cos'],rtol=0,atol=1.e-12)
    assert np.any(p['positions'][ids]//8==f['cue'][:,None]//8,1).sum()==235
    idx=np.arange(384)
    flags={}
    addresses={}
    def total(hit):
        return [hit.sum(),hit[::2].sum(),hit[1::2].sum()]
    for name,row in res['summary'].items():
        score=dot/.07
        if name=='Key' or 'Combined' in name:
            score+=r['prior']
        if name not in ('Raw','Key'):
            adjust=r[name.replace('Combined','Cluster')+'_adjust']
            assert adjust.shape==(384,8) and np.isfinite(adjust).all()
            score+=adjust
            only=p['positions'][ids[idx,adjust.argmax(1)]]
            eq(total(only//8==f['cue']//8),row['alone'])
        choice=ids[idx,score.argmax(1)]
        eq(choice,r[name+'_id'])
        pos=f['positions'][choice]
        same=pos//8==f['cue']//8
        slots=r[name+'_slots']
        eq(slots[:,1],f['q']-128)
        eq(slots[:,0],pos//8*8)
        z=r[name+'_scores']
        assert np.isfinite(z).all()
        for i,slot in enumerate(slots):
            key=(i,*slot) if slot[2]>=0 else (i,0,*slot[1:])
            values=addresses.setdefault(key,(z[i],r[name+'_first'][i]))
            eq(values[0],z[i])
            eq(values[1],r[name+'_first'][i])
        for s in ['_scores','_first','_slots']:
            if name in ('Raw','Key'):
                eq(r[name+s],f['Residual'+name+s])
            eq(r[name+s][same],f['Oracle'+s][same])
        flags[name]=dict(hit=same,exact=pos==f['cue'],wins=(z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0]),
                         both=(r[name+'_first']==f['tgt']).all(1))
        for k,values in flags[name].items():
            eq(total(values),row[k])
    assert len(addresses)==r['unique']
    draw=np.random.default_rng(5282).choice(192,(5000,192))
    for name,delta in res['delta'].items():
        for base_name,cur in delta.items():
            for what,value in cur.items():
                assert check(flags[name][what],flags[base_name][what],draw)==value
        comparisons=[delta['Key' if name=='Combined' else 'Raw']['wins'],delta[name+'Swap']['wins']]
        status='success'
        for x in comparisons:
            if x['total'][0]<8 or x['later'][0]<0:
                status='negative'
                break
            if x['total'][1]<=0:
                status='inconclusive'
        assert res['tests'][name]==status
    assert res['tests']['Clustering']==(res['delta']['Cluster']['Random']['wins']['total'][1]>0)
    assert res['decision']==res['tests']['Cluster']
    print('F536 verified training membership, every finalist score application, all effective reads and decisions.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
