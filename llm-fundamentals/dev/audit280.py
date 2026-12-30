"""F280. CPU-only reference codecs, comparison metrics and saved-result audit."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load
from audit266 import measure as quality
from audit270 import interval

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00268-subword-trits.json'
ARMS = {'Trit':103,'Hybrid':96}


def pack_reference(root,name):
    u = 16*root.astype('f4').reshape(len(root),512)
    assert np.isfinite(u).all()
    if name=='Trit':
        c = np.searchsorted(np.array([-.6,.6],dtype='f4'),u,side='right')
        v = np.zeros((len(u),103),dtype='u1')
        for j in reversed(range(5)):
            v *= 3
            piece = c[:,j::5].astype('u1')
            v[:,:piece.shape[1]] += piece
        return v
    assert name=='Hybrid'
    odd = np.searchsorted([-1,0,1],u[:,1::2],side='right')
    fields = 2*odd+(u[:,::2]>=0)
    words = (fields.reshape(len(u),32,8) @ (8**np.arange(8))).astype('<u4')
    return words.view('u1').reshape(len(u),32,4)[:,:,:3].copy().reshape(len(u),96)


def digits(packet,name):
    n = len(packet)
    assert packet.dtype==np.uint8 and packet.shape==(n,ARMS[name])
    if name=='Trit':
        x = packet
        parts = []
        for _ in range(5):
            x,rem = np.divmod(x,3)
            parts.append(rem)
        y = np.stack(parts,axis=-1).reshape(n,515)
        assert not x.any() and not y[:,512:].any()
        return y[:,:512].reshape(n,2,256)
    v = packet.reshape(n,32,3) @ np.array([1,256,65536])
    fields = ((v[...,None] >> (3*np.arange(8))) & 7).reshape(n,256)
    y = np.empty((n,512),dtype='u1')
    y[:,::2] = fields%2
    y[:,1::2] = fields//2
    return y.reshape(n,2,256)


def unpack_reference(packet,name):
    c = digits(packet,name)
    if name=='Trit':
        y = np.array([-1.,0.,1.])[c]
    else:
        y = np.array([-3.,-1.,1.,3.])[c]
        y[...,::2] = np.array([-2.,2.])[c[...,::2]]
    x = y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1.)
    return x.astype('<f2').astype('f4')


def measure(ids,r,name):
    a = quality(ids,r['pred'],r['cost'],r['donor'],r['wire'])
    c = digits(r['wire'],name)
    probs = np.stack([(c==j).mean(0) for j in range(4)],axis=-1)
    p = probs[probs>0]
    groups = {'trit':probs[:,:,:3]} if name=='Trit' else {
        'sign':probs[:,::2,:2],'two':probs[:,1::2]}
    rpl = ids==r['replaced']
    a.update(leaf=float((ids==r['leaf']).mean()),uncut=float((ids==r['unconstrained']).mean()),
             replace=rpl.mean((1,2)).tolist(),halves=rpl.reshape(2,len(ids),2,32).mean((1,3)).tolist(),
             constant=int((probs==1).sum()),entropy=float(-(p*np.log2(p)).sum()),
             occupancy={k:v.mean(1).tolist() for k,v in groups.items()})
    return a


def passes(a,ref):
    return a['bytes']<112 and a['acc']>=max(.90,ref-.05,a['shuffle']+.30)


def paired(wins):
    effects = {name:{base:interval(wins[name]-wins[base]) for base in ('Frozen'+name,'Sign','Two')}
               for name in ARMS}
    effects['Trit']['Hybrid'] = interval(wins['Trit']-wins['Hybrid'])
    return effects


def check_steps(src,name,info,starts,prior=False):
    assert info['steps']==40000
    assert set(map(int,info['history']))=={0,500,2000,5000,10000,15000,20000,30000,40000}
    for suffix,k in [('.pt','weights'),('.npz','raw'),('-updates.npz','log')]:
        assert digest(src/(name+suffix))==info[k]
    u = np.load(src/(name+'-updates.npz'))
    assert u['log'].shape==(40000,7) and np.isfinite(u['log']).all()
    np.testing.assert_array_equal(u['starts'],starts)
    i = np.arange(1,40001)
    f = np.where(i<=1000,i/1000,.55+.45*np.cos(np.pi*(i-1000)/39000))
    np.testing.assert_array_equal(u['rates'],(f*.00015).astype('f4'))
    if prior:
        mix = np.ones(len(i)) if name=='Sign' else np.minimum(i/10000,1.)
        np.testing.assert_array_equal(u['ramp'],mix.astype('f4'))
    else:
        assert set(u.files)=={'log','rates','starts'}


def controls(f263,f270,meta,ids,starts):
    for src,k in [(f263,'f263'),(f270,'f270')]:
        assert digest(src/'verified.json')==meta[k]
        record = load(src/'verified.json')
        assert record==load(src/'scores.json') and record['setup']==digest(src/'setup.json')
        cfg = load(src/'setup.json')
        assert cfg['f257']==meta['f257']
        for module,h in cfg['code'].items():
            assert digest(HERE/(module+'.py'))==h
    assert cfg['f263']==meta['f263'] and cfg['starts']==meta['starts']==sha256(starts).hexdigest()
    tree = load(f263/'verified.json')
    assert digest(f263/'Mean.pt')==tree['updates']['Mean']['weights']
    assert digest(f263/'Mean.npz')==tree['updates']['Mean']['raw']
    clean = np.load(f263/'Mean.npz')
    np.testing.assert_array_equal(ids,clean['ids'])
    ref = float((clean['pred'][3,0]==ids).mean())
    assert ref==tree['arms']['Mean']['levels'][3]['clean']['acc']
    wins = {}
    for name in ('Sign','Two'):
        check_steps(f270,name,record['updates'][name],starts,prior=True)
        wins[name] = (np.load(f270/(name+'.npz'))['pred']==ids).mean(1)
        assert wins[name].mean()==record['arms'][name]['acc']
    return ref,wins


def recount(out,f257,f263,f270):
    meta = load(out/'setup.json')
    result = load(out/'scores.json')
    assert result==load(out/'verified.json') and result['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC)==meta['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for name,h in meta['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for g,a in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert g['group']==a['group'] and g['metric']==a['metric'] and g['min_count']<=a['count']
        assert g['op']=='==' and g['limit']==a['value']==0
    assert digest(f257/'verified.json')==meta['f257']
    corpus = load(f257/'verified.json')['splits']
    for split in ('train','validation','report'):
        assert digest(f257/(split+'.bin'))==corpus[split]['sha']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    starts = np.random.default_rng(2701).integers(corpus['train']['tokens']-63,size=(40000,32))
    ref,wins = controls(f263,f270,meta,ids,starts)
    assert meta['baseline']==ref==result['reference']
    agree = load(out/'agreement.json')
    labels = {p+n for p in ('','Frozen') for n in ARMS}
    assert set(agree)==set(result['raw'])==labels and max(agree.values())<=1e-5
    assert set(result['arms'])==set(result['frozen'])==set(result['updates'])==set(ARMS)
    original = np.load(f263/'Mean.npz')
    passed = []
    for name,size in ARMS.items():
        check_steps(out,name,result['updates'][name],starts)
        assert result['updates'][name]['raw']==result['raw'][name]
        for group,label in [('frozen','Frozen'+name),('arms',name)]:
            path = out/(label+'.npz')
            assert digest(path)==result['raw'][label]
            r = dict(np.load(path))
            if group=='frozen':
                np.testing.assert_array_equal(r['root'],original['wire3'])
                np.testing.assert_array_equal(r['unconstrained'],original['pred'][3,0])
            packet = r['wire']
            assert packet.shape==(2048,size) and packet.nbytes==2048*size
            np.testing.assert_array_equal(packet,pack_reference(r['root'].view('<f2'),name))
            assert unpack_reference(packet,name).any(-1).all()
            np.testing.assert_array_equal(np.roll(r['pred'],1024,axis=0),r['donor'])
            assert r['replaced'].shape==(2,2048,64)
            for slot in (0,1):
                c = digits(packet,name)
                c[:,slot] = np.roll(c[:,slot],1024,axis=0)
                np.testing.assert_array_equal(digits(r['swapped'][slot],name),c)
            a = result[group][name]
            assert a==measure(ids,r,name)
            w = wins[label] = 1-np.count_nonzero(ids!=r['pred'],axis=1)/64
            assert a['acc']==w.mean() and a['exact']==(w==1.).mean()
            assert a['unique']==len(set(map(bytes,packet)))
            if group=='arms':
                n = int((w*64).sum())
                donor = int((r['donor']==ids).sum())
                if packet.nbytes<112*len(ids) and 10*n>=9*ids.size and (
                    20*(ref*ids.size-n)<=ids.size and 10*(n-donor)>=3*ids.size):
                    passed.append(name)
    assert paired(wins)==result['paired']
    assert passed==result['passed'] and result['decision']==('success' if passed else 'negative')
    print('F280 CPU recount passed. Qualifying arms',passed)


if __name__=='__main__':
    assert __debug__
    recount(*map(Path,sys.argv[1:]))
