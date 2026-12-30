"""CPU recount and independent byte packing for frozen 64-ID roots."""
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np
from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00254-subword-precision.json'
LIMITS = {1:1.,2:1.5,4:2.75,8:4.}


def pack_reference(x,bits):
    a = min(1.,LIMITS[bits]/16)
    m = 2**bits-1
    v = np.clip(x.astype('f8'),-a,a)
    # Assign half-way values to the upper bin.
    thresholds = (2*np.arange(m)+1-m)*a/m
    codes = np.searchsorted(thresholds,v,side='right').reshape(len(x),-1).astype('u1')
    fields = np.unpackbits(codes[...,None],axis=-1,bitorder='little')[...,:bits]
    return np.packbits(fields.reshape(len(x),-1),axis=1,bitorder='little')


def unpack_reference(raw,bits):
    """Read low bits first, look up bin centers, normalize in double precision."""
    stream = np.unpackbits(raw,axis=-1,bitorder='little').reshape(len(raw),512,bits)
    indices = stream @ (2**np.arange(bits))
    centers = np.linspace(-LIMITS[bits],LIMITS[bits],2**bits)
    values = centers[indices].reshape(len(raw),2,256)
    return values / np.linalg.norm(values,axis=-1,keepdims=True)


def measure(ids,pred,cost,donor,packet):
    hit = ids==pred
    assert hit.shape==(2048,64) and pred.shape==cost.shape==donor.shape==hit.shape
    assert np.isfinite(cost).all() and cost.min()>=0
    assert pred.max()<10000 and pred.min()>=0
    return dict(acc=float(hit.mean()),leaves=float(hit.reshape(-1,8).all(1).mean()),
                exact=float(hit.all(1).mean()),bits=float(cost.mean()),
                positions=hit.mean(0).tolist(),shuffle=float((ids==donor).mean()),
                bytes=packet.shape[1],unique=len(np.unique(packet.view(f'V{packet.shape[1]}'))))


def passes(row,ref):
    return (row['acc']>=.90 and row['acc']>=ref['acc']-.05 and row['acc']-row['shuffle']>=.30)


def decision(arms):
    return 'success' if any(passes(a['root1'],a['root16']) for a in arms.values()) else 'negative'


def audit(out,f257,f263):
    setup = load(out/'setup.json')
    assert setup['f257']==digest(f257/'verified.json') and setup['f263']==digest(f263/'verified.json')
    assert digest(SPEC)==setup['spec_sha256']
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for gate,obs in zip(spec['input']+spec['control']+spec['measurement'],setup['observations'],strict=True):
        assert obs['group']==gate['group'] and obs['metric']==gate['metric']
        assert obs['count']>=gate['min_count'] and gate['op']=='==' and gate['limit']==obs['value']
    for key,value in setup['code'].items():
        assert digest(HERE/(key+'.py'))==value
    record = load(out/'verified.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    prior = load(f263/'verified.json')
    assert prior==load(f263/'scores.json') and prior['setup']==digest(f263/'setup.json')
    assert load(f263/'setup.json')['f257']==setup['f257']
    assert digest(f257/'report.bin')==load(f257/'verified.json')['splits']['report']['sha']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    assert set(record['arms'])=={'Mean','Vector'}
    agree = load(out/'agreement.json')
    assert set(agree)==set(record['raw']) and len(agree)==26 and max(agree.values())<=1e-5
    passed = []
    for name,rows in record['arms'].items():
        path = f263/(name+'.npz')
        assert digest(path)==prior['updates'][name]['raw']
        with np.load(path) as f:
            ref = f['wire3']
            saved = f['pred'][3,0]
            np.testing.assert_array_equal(ids,f['ids'])
        assert len(rows)==13
        for key,item in rows.items():
            packet = out/f'{name}-{key}.npz'
            assert digest(packet)==record['raw'][packet.name]
            r = dict(np.load(packet))
            wire,p,y,z = r['wire'],r['pred'],r['donor'],r['cost']
            bits = int(''.join(x for x in key if x.isdigit()))
            assert wire.shape==(2048,bits*64) and wire.dtype==np.uint8
            if bits==16:
                assert key=='root16'
                np.testing.assert_array_equal(wire,ref)
                np.testing.assert_array_equal(p,saved)
                assert setup['baseline'][name]==item['acc']
            elif not key.startswith('tree'):
                np.testing.assert_array_equal(pack_reference(ref.view('<f2'),bits),wire)
            np.testing.assert_array_equal(y,np.roll(p,1024,axis=0))
            assert item==measure(ids,p,z,y,wire)
            counts = Counter(row.tobytes() for row in wire)
            assert len(counts)==item['unique']
            assert abs(math.fsum(z.ravel())/ids.size-item['bits'])<1e-10
            miss = (p!=ids).sum(1)
            assert item['exact']==np.count_nonzero(miss==0)/len(ids)
            assert item['leaves']==np.count_nonzero((p!=ids).reshape(-1,8).sum(1)==0)/(len(ids)*8)
            assert item['acc']==1-miss.sum()/ids.size
            if key=='root1':
                a,b,c = ((pred==ids).sum() for pred in (p,saved,y))
                passed.append(bool(10*a>=9*ids.size and 20*(b-a)<=ids.size and 10*(a-c)>=3*ids.size))
        for where in ('root','descent','tree'):
            rates = [i for i in (1,2,4,8) if passes(rows[f'{where}{i}'],rows['root16'])]
            print(name,where,'passing bits',rates)
    assert record['decision']==decision(record['arms'])==('success' if any(passed) else 'negative')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
