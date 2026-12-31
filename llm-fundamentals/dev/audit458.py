"""F458. Audit event and wall schedules, allocation sizes and decisions without Torch."""
from pathlib import Path
import json
import sys
from math import isfinite
from statistics import median
from audit257 import digest


def main(out,source):
    def read(path):
        return json.loads(path.read_bytes())
    scores = read(out/'verified.json')
    assert scores==read(out/'scores.json') and scores['setup']==digest(out/'setup.json')
    assert read(out/'setup.json')['f456']==digest(source/'verified.json')
    assert scores['raw']==digest(out/'measurements.json')
    data = read(out/'measurements.json')
    ns = [1024,8192,32768,65536,131072,262144]
    arms = ['Dense','Learned']
    for n in ns:
        for arm in arms:
            info = data['hashes'][str(n)][arm]
            capacity = [n]
            if arm=='Learned':
                while capacity[-1]>64:
                    capacity.append((capacity[-1]+7)//8)
            for field,end in [('base',n-64),('end',n)]:
                state = info[field]
                assert state['capacity']==capacity
                assert state['writes']==[end//(8**i) for i in range(len(capacity))]
                assert state['bytes']==4*256*sum(capacity)*(4 if arm=='Dense' else 6)
            assert all(len(info[h])==64 for h in ('logits','prefix','tail'))
    assert len(data['timings'])==2
    for mode in ('Eager','Graph'):
        hits = {}
        for i,n in enumerate(ns):
            wins = 0
            for s,sweep in enumerate(data['timings']):
                row = sweep[str(n)]
                assert len(row['before'])==1 and row['before']==row['after']
                assert all(t>0 for t in row['capture'].values())
                observed = scores[mode]['times'][s][str(n)]
                assert len(row[mode])==8
                assert [x['first'] for x in row[mode]]==[arms[(i+s+j)%2] for j in range(8)]
                for arm in arms:
                    for k in ('event','wall'):
                        samples = [x['pairs'][arm][k] for x in row[mode]]
                        assert all(isfinite(v) and v>0 for v in samples)
                        assert median(samples)==observed[arm][k]
                ratio = observed['Dense']['wall']/observed['Learned']['wall']
                assert ratio==observed['ratio']
                wins += int(ratio>=1.1)
            hits[n] = wins
        crossing = None
        for n in ns[::-1]:
            if hits[n]<2:
                break
            crossing = n
        assert scores[mode]['crossing']==crossing
        low = min(hits[n] for n in ns[-2:])
        assert scores[mode]['decision']==['negative','inconclusive','success'][low]
    assert scores['Graph']['decision']==scores['decision']
    print('Verified 384 blocks, medians, allocation, carry counts and crossovers on CPU.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
