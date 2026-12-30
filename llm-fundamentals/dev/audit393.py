"""F393 CPU recount of schedules, paired text changes and answer versus sibling alignment."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit381
import audit387


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00381-subword-repairloss.json'
N = 8192
STEPS = 16384
TRAIN = ('Text','Wrong','Latent')
eq = np.testing.assert_array_equal


def inputs(out,f257,f348,f357,f381,f387):
    old,ids,_,_,pilot,lr = audit387.inputs(f387,f257,f348,f357,f381)
    summary = load(f387/'verified.json')
    assert summary['setup']==digest(f387/'setup.json') and summary==load(f387/'scores.json')
    assert summary['decision']!='inconclusive'
    assert summary['proof']==digest(f387/'inputs.npz') and summary['readout']==digest(f387/'results.npz')
    assert summary['training']['Side']['weights']==digest(f387/'Side.pt')
    assert summary['training']['Side']['log']==digest(f387/'Side-steps.npz')
    cfg = load(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert cfg['f387']==digest(f387/'verified.json')
    for k,h in cfg['code'].items():
        assert h==digest(HERE/(k+'.py'))
    for k in ('f257','f348','f357','f381','order','rates','draws','frozen','router','torch','device','numpy'):
        assert cfg[k]==old[k]
    assert cfg['archive']==summary['training']['archive']
    assert cfg['initial']==summary['training']['Side']['initial']
    assert all(cfg['checks'][k]['grad']>0 for k in (*TRAIN,'Blend'))
    shuffled = np.roll(np.arange(1048576).reshape(131072,8),65536,axis=0)
    assert audit381.sha(shuffled)==cfg['donors']
    return cfg,pilot,ids,lr


def fits(out,f387,cfg,result,truth,lr):
    assert result['training']['archive']==cfg['archive']
    with np.load(f387/'Side-steps.npz') as z:
        original = z['0']
        assert np.count_nonzero((original==truth).all(-1))==511
        assert np.count_nonzero((z[str(STEPS)]==truth).all(-1))==597
    for arm in TRAIN:
        f = result['training'][arm]
        n = f['steps']
        assert f['initial']==cfg['initial']
        assert (out/(arm+'.pt')).stat().st_size==f['bytes']
        assert digest(out/(arm+'.pt'))==f['weights']
        log = out/(arm+'-steps.npz')
        assert digest(log)==f['log']
        points = {str(i) for i in (0,500,2000,4000,8000,STEPS,n) if i<=n}
        with np.load(log) as z:
            assert set(z)=={'trace','rates'}|points
            eq(original,z['0'])
            eq(lr[:n],z['rates'])
            trace = z['trace']
            assert trace.shape==(n,5) and np.isfinite(trace).all()
            text,latent = trace[:,2],trace[:,3]
            expected = dict(Text=text,Latent=latent,Wrong=text+.5*latent)[arm]
            np.testing.assert_allclose(trace[:,0],expected,rtol=1e-6)
            for j in points:
                right = z[j]==truth
                assert f['history'][j]==dict(acc=right.mean(),exact=right.all(-1).sum())
        low = n>=4000 and all(f['history'][j]['acc']<f['history']['0']['acc']-.2 for j in ('2000','4000'))
        if low:
            assert n==4000 and f['reason']=='pilot dropped over twenty points'
        else:
            assert f['reason']==('complete' if n==STEPS else 'timeout')


def similarity(raw):
    q,answer,sibling,a,b = raw.reshape(-1,5).T
    assert np.isfinite(raw).all() and min(q.min(),answer.min(),sibling.min())>0
    av = (a/np.sqrt(q))/np.sqrt(answer)
    bv = (b/np.sqrt(q))/np.sqrt(sibling)
    assert max(abs(av).max(),abs(bv).max())<=1+1e-12
    return dict(answer=av.mean(),sibling=bv.mean(),margin=(av-bv).mean())


def recount(result,metrics):
    cols = {}
    for arm in TRAIN:
        for name in ('joint','ids'):
            cols[f'{arm}_{name}'] = metrics['Blend'][name]-metrics[arm][name]
    assert cols.keys()==result['paired'].keys()
    d = np.stack(list(cols.values()))
    n = d.shape[1]
    rng = np.random.default_rng(3931)
    samples = np.stack([d[:,rng.choice(n,size=n,replace=True)].sum(1) for _ in range(5000)])
    limits = np.percentile(samples,[2.5,97.5],axis=0)
    check = {}
    for i,(key,values) in enumerate(cols.items()):
        pair = np.array([values.sum(),*limits[:,i]])/(n*(8 if key.endswith('joint') else 64))
        eq(pair,result['paired'][key])
        check[key] = float(pair[1])
    tests = dict(joint_text=check['Text_joint']>=.0025,ids_text=check['Text_ids']>=.001,
                 joint_wrong=check['Wrong_joint']>0,ids_wrong=check['Wrong_ids']>0)
    assert tests==result['checks']
    expected = 'success' if all(tests.values()) else 'negative'
    if min(result['training'][k]['steps'] for k in ['Text','Wrong'])<STEPS:
        expected = 'inconclusive'
    assert result['decision']==expected


def audit(out,f257,f348,f357,f381,f387):
    cfg,pilot,ids,lr = inputs(out,f257,f348,f357,f381,f387)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    fits(out,f387,cfg,result,pilot,lr)
    assert result['readout']==digest(out/'results.npz') and result['geometry']==digest(out/'geometry.npz')
    modes = ('Unchanged','Blend',*TRAIN)
    rows = {}
    values = {}
    where = np.tile(np.arange(8),(N,1))
    target = ids.reshape(N,8,16)[:,:,8:]
    with np.load(out/'results.npz') as z,np.load(f387/'results.npz') as prev:
        loc = z['address']
        eq(loc,prev['address'])
        assert loc.shape==(N,8) and loc.min()>=0 and loc.max()<8
        for mode in ('Unchanged','Side'):
            for suffix in ('','Direct'):
                eq(prev[mode+suffix],z[mode.replace('Side','Blend')+suffix])
        for mode in modes:
            eq(z[mode][loc==where],z[mode+'Direct'][loc==where])
            for suffix,chosen in [('',loc),('Direct',where)]:
                label = mode+suffix
                pred = z[label]
                assert pred.shape==target.shape and pred.dtype==np.uint16 and pred.max()<10000
                rows[label],values[label] = audit387.record(chosen,pred,target,z['Unchanged'+suffix])
    assert rows==result['rows']
    recount(result,values)
    with np.load(out/'geometry.npz') as z:
        assert set(z)==set(modes)
        for mode in modes:
            raw = z[mode]
            assert raw.shape==(N,8,2,5)
            eq(raw[...,1:3],z['Unchanged'][...,1:3])
            angles = similarity(raw)
            for k,v in angles.items():
                assert abs(v-result['alignment'][mode][k])<1e-11
    print('F393 CPU audit passed',len(rows),'conditions',N*8,'questions',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
