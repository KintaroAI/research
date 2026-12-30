"""F250. Independent paired decisions and matched cost checks."""
import numpy as np


def wins(x):
    return (x[:, 0, 0]>x[:, 0, 1]) & (x[:, 1, 1]>x[:, 1, 0])


def recount(s, groups, passed):
    draws = np.random.default_rng(250).integers(256, size=(5000, 256))
    for cell in groups.values():
        base = cell['Broad']['cost']
        for a, r in cell.items():
            c = r['cost']
            assert c['splits']==128*c['heads'] and c['dots']==c['live']+c['splits']
            assert c['rank_inputs']==8*(c['padded']-128*c['heads'])
            for k in ('heads','dots','padded','splits','rank_inputs','queries'):
                assert base[k]==c[k]
            x = np.array(r['scores'])
            w = wins(x)
            assert int(w.sum())==r['both']
            for other, info in r['vs'].items():
                delta = w.astype(int)-wins(np.array(cell[other]['scores']))
                ci = np.quantile(delta[draws].mean(1), [.025,.975])
                assert info['won']==int((delta>0).sum())
                assert info['lost']==int((delta<0).sum())
                np.testing.assert_allclose(ci, info['ci'], atol=1e-12)
    b = groups['8']['Broad']
    target = 163 if s=='1461' else 165
    ok = b['both']>=target and b['median']>0
    for rival in ('Reverse','Late'):
        diff = b['both']-groups['8'][rival]['both']
        ok &= diff>=13 and b['vs'][rival]['ci'][0]>0
    assert bool(ok)==bool(passed)
