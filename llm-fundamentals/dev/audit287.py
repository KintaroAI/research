"""Reconstruct every evaluated context and recount F287 decisions from CPU arrays."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00275-subword-context.json'
WIDTHS = dict(Mean16=1024,Mean8=512,Mean4=256,Mean2=128,Mean1=64,
              Sign=64,Ramp=64,Two=128,Trit=103,Hybrid=96)


def compare(value,want):
    np.testing.assert_allclose(value,want,atol=1e-11,rtol=0)


def audit(out,f257,f263,f266,f270,f280,f258):
    setup = load(out/'setup.json')
    record = load(out/'verified.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md')) and digest(SPEC)==setup['spec_sha256']
    for gate,obs in zip(plan['input']+plan['control']+plan['measurement'],setup['observations'],strict=True):
        assert gate['metric']==obs['metric'] and gate['group']==obs['group']
        assert gate['min_count']<=obs['count'] and gate['limit']==obs['value']==0
    for name,h in setup['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for n,folder in zip((257,263,266,270,280,258),(f257,f263,f266,f270,f280,f258),strict=True):
        assert digest(folder/'verified.json')==setup['f'+str(n)]
    for k,h in record['raw'].items():
        assert digest(out/(k+'.npz'))==h
    assert digest(f258/'terminal.pt')==load(f258/'verified.json')['training']['weights']
    assert digest(f257/'report.bin')==load(f257/'verified.json')['splits']['report']['sha']
    rows = np.fromfile(f257/'report.bin',dtype='<u2')[:2048*768].reshape(-1,768)
    truth,target = rows[:,:64],rows[:,64:80]
    x = dict(np.load(out/'contexts.npz'))
    np.testing.assert_array_equal(x.pop('target'),target)
    reverse = np.r_[1024:2048,0:1024]
    widths = {}
    suffixes = {1,8,16,32,64}
    for k,w in WIDTHS.items():
        if k.startswith('Mean'):
            file = f266/('Mean-root'+k[4:]+'.npz')
            assert digest(file)==load(f266/'verified.json')['raw'][file.name]
        else:
            d = f270 if k in ('Ramp','Sign','Two') else f280
            file = d/(k+'.npz')
            assert digest(file)==load(d/'verified.json')['updates'][k]['raw']
        with np.load(file) as f:
            assert f['wire'].shape==(2048,w)
            np.testing.assert_array_equal(x[k],f['pred'])
        widths[k],widths[k+'8tail'] = w,w+14
        suffixes.update(min(64,size*4//7) for size in (w,w+14))
        np.testing.assert_array_equal(x[k+'8tail'],np.column_stack((x[k][:,:56],truth[:,56:])))
    np.testing.assert_array_equal(x['Other'],truth[reverse])
    for name,source in [('Other8tail',truth),('Swapped8tail',x['Hybrid'])]:
        np.testing.assert_array_equal(x[name],np.column_stack((source[reverse,:56],truth[:,56:])))
    with np.load(out/'tails.npz') as saved:
        assert set(saved)=={'Last'+str(k) for k in suffixes}
        for k in suffixes:
            tag = 'Last'+str(k)
            wire = saved[tag]
            bits = np.unpackbits(wire,axis=-1,bitorder='big')
            assert not bits[:,14*k:].any()
            restored = bits[:,:14*k].reshape(2048,k,14) @ (1<<np.arange(13,-1,-1))
            np.testing.assert_array_equal(restored,truth[:,-k:])
            np.testing.assert_array_equal(restored,x[tag])
            widths[tag] = wire.shape[1]
    assert set(x)==set(widths)|{'Other','Other8tail','Swapped8tail'}
    costs,pred = (dict(np.load(out/(name+'.npz'))) for name in ('costs','predictions'))
    assert set(costs)==set(pred)==set(record['arms'])==set(x)
    replay = load(out/'agreement.json')
    assert set(replay)==set(x) and max(replay.values())<1e-5
    draws = np.random.default_rng(2871).integers(len(rows),size=(5000,len(rows)))
    upper = {}
    for name,score in record['arms'].items():
        assert score['width']==widths.get(name)
        assert costs[name].shape==pred[name].shape==(2048,16)
        assert np.isfinite(costs[name]).all() and costs[name].min()>=0
        assert pred[name].max()<10000
        compare(score['positions'],np.average(costs[name],axis=0))
        refs = {'Last64'}
        if name in widths:
            refs.add('Last'+str(min(64,widths[name]*4//7)))
        if name.endswith('8tail'):
            refs.add('Last8')
            if name.removesuffix('8tail') in x:
                refs.add(name.removesuffix('8tail'))
        if name=='Hybrid8tail':
            refs.add('Swapped8tail')
        assert set(score['against'])==refs
        for key,n in [('first',1),('mean',16)]:
            part = pred[name][:,:n]
            compare(score[key]['accuracy'],np.mean(part==target[:,:n]))
            compare(score[key]['agreement'],np.mean(part==pred['Last64'][:,:n]))
            compare(score[key]['bits'],np.average(costs[name][:,:n]))
            for ref in refs:
                point = score['against'][ref][key]
                delta = costs[name][:,:n].mean(1)-costs[ref][:,:n].mean(1)
                compare(point['delta'],delta.mean())
                ci = np.percentile(delta[draws].mean(1),[2.5,97.5])
                compare(point['ci95'],ci)
                if name=='Hybrid8tail' and key=='mean':
                    upper[ref] = ci[1]
    checks = {k:upper[k]<0 for k in ['Last8','Hybrid','Swapped8tail']}
    checks['Last64'] = upper['Last64']<.05
    assert record['checks']==checks
    assert record['decision']==('success' if all(checks.values()) else 'negative')
    assert record['efficient']==(all(checks.values()) and upper['Last62']<0)
    print('F287 independent CPU recount',len(x),'contexts',record['decision'],record['efficient'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
