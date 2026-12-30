"""F407. Synthetic changes to spelling, readout policy and protected context."""
import numpy as np
import fallback_probe as p


if __name__ == '__main__':
    assert __debug__ and p.controls() == 5
    x = np.tile(np.array([[-2., -3.], [-3., -2.]]), (p.N, 1, 1))
    f = np.tile(np.array([[-3., -2.], [-3., -2.]]), (p.N, 1, 1))
    g = np.array([True, False]*(p.N//2))
    ok = np.stack((g, ~g))
    raw = dict(coins=np.zeros(p.N, int), Suffix=f, Recent=x, TreeAccept=ok, RareAccept=ok)
    for name in p.SEARCHES:
        for form in p.MODES:
            raw[name+form] = np.stack([x, x])
    data = dict.fromkeys(p.SOURCES, raw)
    assert len(p.reads(data, True)) == 72
    pred = p.reads(data)
    assert len(pred) == 144
    p.eq(pred['400-Tree-Walk-96-Force-fixed'], pred['400-Tree-Walk-160-Force-fixed'])
    p.eq(p.win(pred['400-Tree-Walk-96-Hard-fixed']), g)
    p.eq(p.win(pred['400-Tree-Walk-160-Hard-fixed']), np.ones(p.N, bool))
    p.eq(p.win(pred['400-Tree-Walk-96-Soft-fixed']), g)
    p.eq(p.win(pred['400-Tree-Walk-160-Soft-fixed']), np.ones(p.N, bool))
    assert p.cost('404', 'Anchor', '96', g, 'Hard') == 1080
    assert p.cost('400', 'Anchor', '160', g, 'Hard') == 1080
    print('Verified live assignment, mixtures, unchanged Force, budgets, strict ties and thresholds')
