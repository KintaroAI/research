"""Independent CPU recount of F473 generation times, budgets and samples."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest


def audit(root,ref):
    r = load(root/'verified.json')
    assert r==load(root/'scores.json') and r['setup']==digest(root/'setup.json')
    assert r['raw']==digest(root/'measurements.json')
    source = load(ref/'verified.json')
    assert load(root/'setup.json')['f468']==digest(ref/'verified.json')
    trace = load(root/'measurements.json')
    words = np.load(ref/'outputs.npz')
    ns = [1024,4096,16384,65536,131072,262144,262144]
    seeds = [468000,468008,468016,468024,473001,473002,468032]
    ratios = np.zeros((6,2))
    for i,n in enumerate(ns):
        key = 'long' if i==6 else str(n)
        rec = trace['records'][key]
        assert rec['length']==n and rec['seed']==seeds[i]
        k = 2048 if i==6 else 256
        assert rec['steps']==k
        if i not in [4,5]:
            saved = source['table'][str(n)]['windows'][0]
            np.testing.assert_array_equal(rec['Learned']['ids'],words[f'{n}_0_compact'])
            assert saved['suffix']==rec['Learned']['tail']
            assert saved['prefix']==rec['Learned']['prompt']
        arms = ['Learned'] if i==6 else ['Dense','Learned']
        for j in range(2):
            group = trace['series'][j][key]
            assert group['after']==group['before'] and len(group['after'])==1
            assert len(group['series'])==8 and group['noise_bytes']==4*k*10000
            assert [v['first'] for v in group['series']]==[arms[(i+j+s)%len(arms)] for s in range(8)]
            times = r['times'][j][key]
            for arm in arms:
                samples = rec[arm]['ids']
                assert len(samples)==k and min(samples)>=0 and max(samples)<10000
                size,by = n,n
                if arm=='Learned':
                    while by>64:
                        by = (by+7)//8
                        size += by
                assert rec[arm]['kv']==4096*size
                assert rec[arm]['count']==([3,3,4,4,4,4,5][i] if arm=='Learned' else 4)
                for v in ['wall','event']:
                    t = sorted(block['results'][arm][v] for block in group['series'])
                    assert min(t)>0 and np.isfinite(t).all() and (t[3]+t[4])/2==times[arm][v]
                startup = group[arm]
                for v,value in startup.items():
                    assert value>0 and times[arm][v]==value
                total = group['draw']+sum(value for tag,value in startup.items() if tag!='capture')
                assert abs(times[arm]['gross']-total)<1.e-7
            if i<6:
                for field in ['wall','gross']:
                    assert times['Dense'][field]/times['Learned'][field]==times[field]
                ratios[i,j] = times['wall']
    passed = ratios>=1.10
    status = 'success' if passed[4:].all() else 'inconclusive' if passed[4:].any(1).all() else 'negative'
    onset = next((ns[i] for i in range(6) if passed[i:].all()),None)
    assert r['decision']==status and r['crossing']==onset
    print('Recovered schedules, cache sizes, saved samples, preparation, throughput and crossing.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
