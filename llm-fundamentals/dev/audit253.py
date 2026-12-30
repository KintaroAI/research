"""F253. Recount decisions and the number of candidates presented to top-k."""
import numpy as np


def wins(x):
    return (x[:, 0, 0]>x[:, 0, 1]) & (x[:, 1, 1]>x[:, 1, 0])


def recount(seed, results, passed):
    hit = True
    for factor, arms in results.items():
        base = arms['Broad']
        r = base['cost']
        assert r['rank']==8*r['votes']
        family, wave = (arms[a]['cost'] for a in ('Family','Wave'))
        root = wave['rank']-wave['heads']*sum([64,64,32,32,16,16,16])
        assert 5*128/int(factor)<=root/r['heads']<=6*128/int(factor)
        assert family['rank']==root+r['heads']*sum([64,96,112,128,136,144,152])
        for a, u in arms.items():
            x = np.array(u['scores'])
            old = np.array(base['scores'])
            both = wins(x)
            good = -(x[:, 0, 0].sum()+x[:, 1, 1].sum())/(2*len(x))
            assert both.sum()==u['both'] and abs(good-u['correct_bits'])<1e-10
            flips = int((wins(old)!=both).sum())
            assert flips==u['vs']['lost']+u['vs']['won']
            c = u['cost']
            assert c['heads']==r['heads']
            assert c['padded']==r['padded'] and c['votes']==r['votes']
            assert c['dots']-r['dots']==2*(c['split']-r['split'])
            assert c['full']<=r['heads'] and c['full']*128<=c['split']
            if a=='Family':
                hit &= (flips<=2 and int(both.sum())>=(163 if seed=='1461' else 165)
                        and good-base['correct_bits']<=.01 and c['rank']*5<=r['rank']
                        and c['split']==128*r['heads'] and c['dots']==r['dots'])
    assert hit==passed
