"""F429. Recount GPU timings independently without loading models."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from subword_common import write


def check(out,old,previous):
    scores = load(out/'scores.json')
    setup = load(out/'setup.json')
    assert scores['setup']==digest(out/'setup.json') and setup['f423']==digest(previous/'verified.json')
    assert load(previous/'setup.json')['f415']==digest(old/'verified.json')
    anchor = scores['anchor']
    for k,a in anchor.items():
        assert a==np.mean([t['32768'][k]['ms'] for t in load(previous/'verified.json')['timing']])
    good = True
    hits = []
    for i,table in enumerate(scores['timing']):
        events = load(out/f'timing{i}.json')
        found = []
        for n in (32768,65536,131072,262144):
            t = table[str(n)]
            for k in ['Fused','Dense']:
                raw = np.array(events[str(n)][k])
                assert raw.shape==(8,2) and np.all(raw>0)
                assert t[k]==np.median(raw[:,0]) and t[k+'peak']==raw[:,1].max()
                if n==32768:
                    good &= abs(t[k]-anchor[k])<=anchor[k]/4
            assert t['ratio']==t['Dense']/t['Fused']
            found.append(t['Dense']>=1.1*t['Fused'])
            m = n
            sizes = [m]
            while m>64:
                m //= 8
                sizes.append(m)
            stat = scores['counts'][str(n)]
            assert stat['last']==sum(min(s,64) for s in sizes)
            assert stat['entries']==stat['last']-8*(len(sizes)-1)
            assert stat['depth']==setup['trace'][str(n)]['levels']==len(sizes)
        hits.append(found)
    assert len(hits)==2
    totals = np.sum(hits,axis=0)
    if good:
        verdict = ['negative','inconclusive','success'][min(totals[2:])]
        missing = [i for i,n in enumerate(totals) if n<2]
        expected = [32768,65536,131072,262144,None][max(missing,default=-1)+1]
    else:
        verdict,expected = 'inconclusive',None
    assert (verdict,expected)==(scores['decision'],scores['crossover'])
    write(out/'verified.json',scores)
    print('CPU recount agrees on times, score counts, crossing and anchor.')


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
