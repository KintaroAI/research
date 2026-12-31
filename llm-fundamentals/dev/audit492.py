"""F492 CPU recount of window indices, reference weights and paired comparisons."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bounds(delta,donor=False):
    avg = np.array([np.mean(row) for row in delta])
    size = len(avg)
    if donor:
        assert size==28
        avg = np.array([.5*(avg[j]+avg[j+14]) for j in range(14)])
        size = 14
    take = np.random.default_rng(4921).choice(size,(5000,size))
    dist = np.sort(avg[take].mean(axis=1))
    return [avg.mean(),dist[124]*.025+dist[125]*.975,dist[4874]*.975+dist[4875]*.025]


def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-12)


def audit(out,*inputs):
    setup = json.loads((out/'setup.json').read_text())
    score = json.loads((out/'verified.json').read_text())
    assert score==json.loads((out/'scores.json').read_text())
    assert score['raw']==digest(out/'outputs.npz') and score['setup']==digest(out/'setup.json')
    for k,d in zip((415,423,420,431,433,435,480),inputs[1:],strict=True):
        assert setup[f'f{k}']==digest(d/'verified.json')
    assert setup['report']==digest(inputs[0]/'report.bin')
    ids = np.memmap(inputs[0]/'report.bin',dtype='<u2',mode='r')
    data = dict(np.load(out/'outputs.npz'))
    lengths = [1024,4096,16384,65536,131072,262144]
    paired = {}
    for n in lengths:
        points = np.arange(65536+max(n,65536),65536*29+1,max(n,65536))
        paired[n] = [int(end/65536)-2 for end in points]
        np.testing.assert_equal(data[str(n)+'ends'],points)
        for i,end in enumerate(points):
            np.testing.assert_equal(data[str(n)+'targets'][i],ids[end-511:end+1])
    arms = ('Dense','Learned','DenseLong','LearnedLong','LocalLong','LocalFirstLong','TreeFirstLong')
    assert set(score['decision'])==set(arms[2:]) and set(score['results'])==set(arms)
    for i,name in enumerate(arms):
        d = inputs[3] if i<2 else inputs[-2] if i<4 else inputs[-1]
        ref = json.loads((d/'verified.json').read_text())[name]
        key,step = ('checkpoints',800) if i<2 else ('states',16384)
        assert digest(d/f'{name}-{step}.pt')==ref[key][-1]
        row = score['results'][name]
        for n in lengths:
            tag = name+str(n)
            a = data[tag]
            ix = paired[n]
            assert a.shape==data[tag+'choice'].shape==(len(ix),512)
            assert np.isfinite(a).all() and (a>=0).all()
            v = row[str(n)]
            equal(v['bits'],a.mean())
            assert v['blocks']==len(ix)
            for key,delta in [
                ('own',a-data[name+('1024' if i<2 else '4096')][ix]),
                ('dense4k',a-data['DenseLong4096'][ix]),
                ('full',data[('Dense' if i<2 else 'DenseLong')+str(n)]-a)]:
                equal(v[key],bounds(delta))
        for op,base in [('Swap','65536'),('Shift','4096')]:
            if i<2 and op=='Shift':
                continue
            a,b = name+op,name+base
            diff = data[a]-data[b]
            v = row[op]
            equal(v['change'],bounds(diff,op=='Swap'))
            equal(v['absolute'],np.abs(diff).mean())
            equal(v['peak'],np.abs(diff).max())
            assert v['changed']==np.count_nonzero(data[a+'choice']!=data[b+'choice'])
            if (name,op) in [('LocalLong','Swap'),('LearnedLong','Shift')]:
                assert not v['changed'] and not np.any(diff)
        if i>=2:
            def verdict(terms):
                cells = [row[n][k] for k in terms for n in ('65536','16384')]
                if any(v[0]>=.03 for v in cells):
                    return 'negative'
                return 'inconclusive' if any(v[2]>=.03 for v in cells) else 'success'
            assert score['decision'][name]==dict(stable=verdict(['own']),practical=verdict(['dense4k']),
                                                   competitive=verdict(['own','dense4k']))
    print('Verified source weights, positions, labels, costs, choices, paired intervals and decisions.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
