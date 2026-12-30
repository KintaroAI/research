"""Recount F274 text, discrete symbols and stable parameters on the CPU."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import load,digest
from audit272 import measure,stop


def audit(out,f257,f264,f272):
    setup = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    here = Path(__file__).parent
    spec = here.parent/'tasks/00262-subword-protected.json'
    assert digest(spec)==setup['spec_sha256'] and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for k,v in setup['code'].items():
        assert digest(here/(k+'.py'))==v
    assert all(row['value']==0 for row in setup['observations'])
    for src,key in [(f257,'f257'),(f264,'f264'),(f272,'f272')]:
        assert digest(src/'verified.json')==setup[key]
    old = load(f272/'verified.json')
    assert old['training']['history']==result['previous'] and old['initial']==result['initial']
    assert digest(out/'results.npz')==result['raw'] and load(out/'agreement.json')['loss']<=1e-5
    info = result['training']
    assert digest(out/'terminal.pt')==info['weights'] and digest(out/'updates.npz')==info['log']
    state = torch.load(out/'terminal.pt',map_location='cpu',weights_only=True)
    original = torch.load(f264/'G4.pt',map_location='cpu',weights_only=True)
    for k,v in original.items():
        assert torch.equal(v,state[k])
    assert torch.equal(state['upper.table.weight'],state['base.table.weight'])
    assert sum(v.numel() for v in original.values())==setup['resident']-setup['trainable']
    assert sum(v.numel() for k,v in state.items() if k!='upper.table.weight')==setup['resident']
    n = info['steps']
    assert n==(10000 if stop(info['history']) else 30000)
    logged = np.load(out/'updates.npz')
    assert logged['log'].shape==(n,8) and np.isfinite(logged['log']).all()
    prior = np.load(f272/'updates.npz')
    for k in ('starts','rates'):
        m = min(n,len(prior[k]))
        np.testing.assert_array_equal(logged[k][:m],prior[k][:m])
    src = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    ix = np.random.default_rng(2721).integers(len(src)-63,size=(30000,32))
    np.testing.assert_array_equal(logged['starts'],ix[:n])
    k = np.arange(1,n+1)
    rate = np.where(k<=1000,k/1000,.55+.45*np.cos(np.pi*(k-1000)/29000))*.00015
    np.testing.assert_allclose(rate,logged['rates'],rtol=1e-6,atol=0)
    raw = dict(np.load(out/'results.npz'))
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    assert np.array_equal(raw['ids'],ids)
    assert sha256(raw['wire0']).hexdigest()==setup['initial']
    assert np.mean(ids==raw['pred'][0])==old['initial'][0]['acc']
    assert result['levels']==measure(raw,int(np.bincount(src).argmax()))
    passed = True
    for d,rec in enumerate(result['levels']):
        scores = (raw['pred'][d]==ids).mean()
        assert scores==rec['acc']
        assert rec['top']==Counter(map(bytes,raw[f'wire{d}'])).most_common(1)[0][1]/(16384>>d)
        passed &= rec['top']<=.05
        y = np.roll(raw['pred'][d],1024,axis=0)
        np.testing.assert_array_equal(y,raw['donor'][d])
        if not d:
            passed &= scores>=.85
            continue
        m = 1<<d
        target = ids.reshape(-1,m,8)
        leaf = raw['pred'][0].reshape(target.shape)
        copied,guessed = [],[]
        for j in range(m):
            copied.append((leaf[:,j,None]==target).mean())
            f = np.full_like(target,setup['common'])
            f[:,j] = leaf[:,j]
            guessed.append((f==target).mean())
        assert np.mean(copied)==rec['copy'] and np.mean(guessed)==rec['default']
        passed &= scores>=max(rec['copy']+.05,rec['default']+.01,rec['donor']+.10)
        def fields(a):
            b = np.unpackbits(a,axis=1,bitorder='little').reshape(-1,16,12)
            return b @ (2**np.arange(12))
        truth,pred = map(fields,(raw[f'wire{d-1}'],raw[f'down{d}{d-1}']))
        mode = sum(np.bincount(col).max() for col in truth.T)/truth.size
        assert rec['expand'][str(d-1)]['symbol']==(truth==pred).mean()
        passed &= (truth==pred).mean()>=mode+.02
    assert result['decision']==('success' if passed else 'negative')
    print('F274 CPU stable parameters and recovery verified',result['decision'])


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
