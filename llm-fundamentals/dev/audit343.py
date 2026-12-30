"""F343. Rebuild the fixed-byte streams and all panel counts without the inference code."""
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit266 import pack_reference


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00331-subword-breadth.json'
ARMS = ('Plain','Random')


def inputs(out,f257,f266,f324):
    s,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md')) and digest(SPEC)==s['spec_sha256']
    for requirement,item in zip(spec['input']+spec['control']+spec['measurement'],s['observations'],strict=True):
        assert requirement['group']==item['group'] and requirement['metric']==item['metric']
        assert requirement['limit']==item['value']==0 and requirement['op']=='=='
        assert requirement['min_count']<=item['count']
    for module,h in s['code'].items():
        assert digest(HERE/(module+'.py'))==h
    for name,folder in (('f257',f257),('f266',f266),('f324',f324)):
        q = load(folder/'verified.json')
        assert s[name]==digest(folder/'verified.json') and q==load(folder/'scores.json')
        assert q['setup']==digest(folder/'setup.json')
        if name!='f257':
            legacy = load(folder/'setup.json')
            assert legacy['f257']==s['f257']
            for k in legacy['code'].keys() & s['code'].keys():
                assert legacy['code'][k]==s['code'][k]
    assert '4090' in s['device'] and s['device']==legacy['device']
    master = load(f257/'verified.json')
    for k,meta in master['splits'].items():
        assert digest(f257/(k+'.bin'))==meta['sha']
    stream = np.fromfile(f257/'report.bin',dtype='<u2')
    ids = np.stack([stream[i:i+512] for i in range(0,512*3072,3072)])
    for n in (256,512):
        assert len(np.unique(ids[:,:n],axis=0))==512
    freq = master['splits']['train']['frequencies']
    popular = sorted(range(10000),key=lambda x:(-freq[x],x))[:100]
    assert set(r['arms'])==set(r['paired'])==set(ARMS)
    for name in ARMS:
        assert q['training'][name]['weights']==digest(f324/name/'Mean.pt')
        assert q['raw'][name]==digest(f324/(name+'.npz'))
        assert [item['clean']['acc'] for item in q['arms'][name]['levels']]==s['baselines'][name]
    return r,q,ids,popular


def definitions(n):
    budgets = (1024,) if n==256 else (1024,2048)
    for budget in budgets:
        for halves in range(1,33):
            if n%halves or n//halves not in (16,32,64,128,256):
                continue
            width = n//halves
            precision = budget//(halves*64)
            if precision in (1,2,4,8,16) and precision*halves*64==budget:
                yield f'{n}_{width}_{precision}',width,precision,budget


def rebuild(first,second,width,precision,n):
    k = 'wire'+str({16:1,32:2,64:3,128:4,256:5}[width])
    blocks = first[k].reshape(512,-1)
    if n==512:
        blocks = np.hstack((blocks,second[k].reshape(512,-1)))
    if precision==16:
        return blocks
    converted = pack_reference(blocks.reshape(-1,1024).view('<f2'),precision)
    return converted.reshape(512,-1)


def recount(record,item,ids,popular,wire,n,width,bits,budget):
    assert record['wire'].dtype==np.uint8 and record['wire'].shape==(len(ids),budget)
    np.testing.assert_array_equal(record['wire'],wire)
    y = record['pred']
    wrong = record['donor']
    loss = record['loss']
    assert y.shape==wrong.shape==loss.shape==ids.shape and np.isfinite(loss).all() and loss.min()>=0
    assert y.dtype==wrong.dtype==np.uint16 and y.max()<10000 and y.min()>=0
    np.testing.assert_array_equal(wrong,np.concatenate(np.split(y,2)[::-1]))
    assert np.all(np.any(wire[:len(ids)//2]!=wire[len(ids)//2:],axis=1))
    miss = y!=ids
    common = np.isin(ids,popular)
    assert min(common.sum(),(~common).sum())>=30000
    first = {}
    for value,error in zip(ids.ravel(),miss.ravel()):
        first.setdefault(int(value),bool(error))
    actual = dict(tokens=n,span=width,bits=bits,slots=2*n//width,bytes=budget,
                  acc=1-miss.sum()/ids.size,shuffle=(wrong==ids).mean(),
                  whole=np.count_nonzero(miss.sum(1)==0),
                  exact=np.count_nonzero(miss.reshape(-1,width).sum(1)==0),
                  top100=np.count_nonzero(~miss&common)/common.sum(),
                  tail=np.count_nonzero(~miss&~common)/(~common).sum(),
                  types=len(first),first=len(first)-sum(first.values()),
                  distinct=len(Counter(row.tobytes() for row in wire)))
    expected = dict(item)
    assert abs(expected.pop('bpi')-math.fsum(loss.ravel())/ids.size)<=1e-10
    assert actual==expected
    return miss.sum(1)


def interval(baseline,errors,n,observed):
    gain = (baseline-errors)/n
    draw = np.random.default_rng(3431).choice(len(gain),size=(5000,len(gain)))
    limits = np.percentile(gain[draw].mean(1),[2.5,97.5])
    np.testing.assert_allclose(observed['ci95'],limits,rtol=0,atol=1e-12)
    assert observed['estimate']==gain.mean()
    return limits[0]


def audit(out,f257,f266,f324):
    r,old,ids,popular = inputs(out,f257,f266,f324)
    names = set()
    sizes = [256,512] if r['decision']=='success' else [256]
    assert ('extension' in r)==(512 in sizes)
    keys = {label for n in sizes for label,*_ in definitions(n)}
    errors = load(out/'agreement.json')
    for name in ARMS:
        assert set(r['arms'][name])==keys==set(r['paired'][name])
        first,second = {},{}
        with np.load(f324/(name+'.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'],ids[:,:256])
            first.update({k:z[k] for k in z.files if k.startswith('wire')})
            clean = z['pred'][5,0]
        if 512 in sizes:
            path = out/(name+'_second.npz')
            assert r['raw'][path.name]==digest(path)
            names.add(path.name)
            with np.load(path,allow_pickle=False) as z:
                second.update(dict(z))
            assert set(first)==set(second)
            for k,v in first.items():
                assert second[k].shape==v.shape and second[k].dtype==v.dtype==np.uint8
        for n in sizes:
            counts = {}
            for label,width,bits,budget in definitions(n):
                path = out/(name+'_'+label+'.npz')
                assert digest(path)==r['raw'][path.name] and 0<=errors[path.name]<=1e-5
                names.add(path.name)
                raw = rebuild(first,second,width,bits,n)
                with np.load(path,allow_pickle=False) as z:
                    result = dict(z)
                if n==512 and budget==2048:
                    with np.load(out/f'{name}_256_{width}_{bits}.npz') as half:
                        for item in ('pred','wire','donor'):
                            np.testing.assert_array_equal(result[item][:,:half[item].shape[1]],half[item])
                if bits==16:
                    np.testing.assert_array_equal(result['pred'][:,:256],clean)
                info = r['arms'][name][label]
                counts[label] = recount(result,info,ids[:,:n],popular,raw,n,width,bits,budget)
            for label,count in counts.items():
                low = interval(counts[f'{n}_256_16'],count,n,r['paired'][name][label])
                if name!='Plain' or label!=f'{n}_128_8':
                    continue
                hits = n*512-int(count.sum())
                base = n*512-int(counts[f'{n}_256_16'].sum())
                shuffled = int(r['arms'][name][label]['shuffle']*n*512)
                checks = dict(accuracy=10*hits>=9*n*512,gain=10*(hits-base)>=n*512,
                              positive=low>0,isolation=10*(hits-shuffled)>=3*n*512)
                if n==256:
                    fp = int(old['arms'][name]['levels'][4]['clean']['acc']*n*512)
                    checks['retained'] = 20*(fp-hits)<=n*512
                item = r if n==256 else r['extension']
                assert item['checks']==checks
                assert item['decision']==('success' if all(checks.values()) else 'negative')
    assert names==set(r['raw']) and set(errors)=={p for p in names if not p.endswith('_second.npz')}
    print('F343 CPU packing and recount passed',sizes,len(errors),'settings',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    audit(*map(Path,sys.argv[1:]))
