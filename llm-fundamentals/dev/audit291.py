"""F291. CPU-only verification of the 96-byte discrete root."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from audit257 import load,digest
from audit266 import measure as quality
from audit270 import interval
import audit280 as baseline

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00279-subword-dictionary.json'


def unpack(w):
    assert w.shape==(len(w),96) and w.dtype==np.uint8
    x = np.unpackbits(w,axis=1,bitorder='little').reshape(len(w),32,2,12)
    return (x @ (1<<np.arange(12))).transpose(0,2,1)


def occupancy(ids):
    counts = np.stack([np.bincount(y,minlength=4096) for y in ids.reshape(len(ids),-1).T])
    p = counts/len(ids)
    entropy = -(p*np.log2(np.maximum(p,1e-30))).sum(1)
    return dict(constant=int((p==1).sum()),entropy=float(entropy.sum()),fields=entropy.tolist(),
                dominant=p.max(1).tolist(),unique_symbols=(counts>0).sum(1).tolist())


def measure(ids,r,name):
    if name=='Hybrid':
        return baseline.measure(ids,r,name)
    row = quality(ids,r['pred'],r['cost'],r['donor'],r['wire'])
    rates = ids==r['replaced']
    row.update(leaf=float((ids==r['leaf']).mean()),uncut=float((ids==r['unconstrained']).mean()),
               replace=rates.mean((1,2)).tolist(),halves=rates.reshape(2,len(ids),2,32).mean((1,3)).tolist(),
               **occupancy(unpack(r['wire'])))
    return row


def check_dictionary(r):
    """Audit score optimality independently of GPU argmax and reduction order."""
    code = unpack(r['wire'])
    table = r['table'].astype('f8')
    assert table.shape==(4096,32,8)
    np.testing.assert_allclose(np.linalg.norm(table,axis=2),1.,rtol=1e-6)
    root = r['root'].view('<f2').reshape(-1,2,32,8).astype('f8')
    selected = table[code,np.arange(32)]
    expected = selected/np.sqrt(32)
    got = r['received'].view('<f2').reshape(expected.shape)
    np.testing.assert_allclose(got,expected,rtol=.00051,atol=1e-7)
    for k in range(32):
        inp = root[:,:,k].reshape(-1,8)
        target = np.sum(inp*selected[:,:,k].reshape(-1,8),axis=1)
        for x,v in zip(np.split(inp,len(inp)//256),np.split(target,len(inp)//256),strict=True):
            np.testing.assert_allclose((x@table[:,k].T).max(1),v,rtol=0,atol=2e-6)
    for j,w in enumerate(r['swapped']):
        expected = code.copy()
        expected[:,j] = np.roll(expected[:,j],len(code)//2,axis=0)
        np.testing.assert_array_equal(expected,unpack(w))


def effects(wins):
    return {k:{j:interval(wins[k]-wins[j]) for j in ('Frozen'+k,'Fixed','Hybrid','Sign','Two') if j!=k}
            for k in ('Fixed','Learned','Hybrid')}


def success(row,deltas):
    return (row['acc']>=max(.90,row['shuffle']+.30) and row['constant']==0 and
            all(deltas[k]['ci95'][0]>0 for k in ('Fixed','Hybrid')))


def audit(out,f257,f263,f270):
    cfg = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for g,a in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert g['group']==a['group'] and g['metric']==a['metric'] and g['min_count']<=a['count']
        assert g['op']=='==' and g['limit']==a['value']==0
    assert digest(f257/'verified.json')==cfg['f257']
    for k,x in load(f257/'verified.json')['splits'].items():
        assert digest(f257/(k+'.bin'))==x['sha']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    n = (f257/'train.bin').stat().st_size//2
    starts = np.random.default_rng(2701).integers(n-63,size=(40000,32))
    ref,wins = baseline.controls(f263,f270,cfg,ids,starts)
    assert result['reference']==ref and cfg['starts']==sha256(starts).hexdigest()
    agree = load(out/'agreement.json')
    assert set(agree)==set(result['raw']) and len(agree)==6 and max(agree.values())<=1e-5
    table = None
    original = np.load(f263/'Mean.npz')
    for name in ('Fixed','Learned','Hybrid'):
        baseline.check_steps(out,name,result['updates'][name],starts)
        assert result['updates'][name]['raw']==result['raw'][name]
        for group,label in [('frozen','Frozen'+name),('arms',name)]:
            path = out/(label+'.npz')
            assert digest(path)==result['raw'][label]
            r = dict(np.load(path))
            if group=='frozen':
                assert (r['unconstrained']==original['pred'][3,0]).mean()==cfg['match']>=.99
                if name=='Fixed':
                    first = r
                elif name=='Learned':
                    for k in first:
                        np.testing.assert_array_equal(first[k],r[k])
            if name!='Hybrid':
                check_dictionary(r)
                if table is None:
                    table = r['table']
                assert np.array_equal(table,r['table'])==(label!='Learned')
            else:
                x = r['root'].view('<f2').reshape(-1,2,256)
                np.testing.assert_array_equal(r['wire'],baseline.pack_reference(x,name))
                for j in range(2):
                    m = r['wire'].copy().reshape(-1,2,48)
                    m[:,j] = np.roll(m[:,j],1024,axis=0)
                    np.testing.assert_array_equal(m.reshape(-1,96),r['swapped'][j])
            np.testing.assert_array_equal(r['donor'],np.roll(r['pred'],1024,axis=0))
            assert measure(ids,r,name)==result[group][name]
            wins[label] = (ids==r['pred']).mean(1)
    assert effects(wins)==result['paired']
    x = result['arms']['Learned']
    gains = result['paired']['Learned']
    passed = (x['constant']==0 and x['acc']>=.90 and x['acc']-x['shuffle']>=.30
              and min(gains[k]['ci95'][0] for k in ('Fixed','Hybrid'))>0)
    assert ('success' if passed else 'negative')==result['decision']
    print('F291 independent wire and matched comparison audit passed.')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
