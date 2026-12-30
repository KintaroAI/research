"""F404. Check query isolation, placement, fixed and live routes, and strict pair scores."""
import numpy as np
import protectrecent_probe as p


if __name__ == '__main__':
    assert __debug__
    p.controls()
    cfg = p.schedule(p.prior.schedule())
    alt = p.paths(cfg['sample'][:, 0], cfg['sample'])['Unrelated']
    p.eq(alt[:, 0], cfg['sample'][:, 1])
    assert not (alt[:, 0] == alt[:, 1]).any()
    recent = np.full((p.COUNT, 2, 2), -3.)
    long = np.tile(np.array([[-1., -5.], [-5., -1.]]), (2, p.COUNT, 1, 1))
    long[1] = long[1, :, ::-1]
    ok = np.ones((2, p.COUNT), bool)
    ok[1] = False
    a = dict(**cfg, Recent=recent, TreeWalk=long, TreeAccept=ok)
    for rule in p.prior.READERS:
        assert p.win(p.scores(a, 'Tree', 'Walk', rule, False)).all()
        assert not p.win(p.scores(a, 'Tree', 'Walk', rule, True)).any()
    ok[:] = False
    p.eq(p.scores(a, 'Tree', 'Walk', 'Hard', False), recent)
    np.testing.assert_allclose(np.exp2(p.scores(a, 'Tree', 'Walk', 'Soft', False)),
                               np.exp2(long[0])/16+np.exp2(recent)*15/16)
    assert p.positions('Walk', 384) == dict(Force=1208, Hard=1208, Soft=1368)
    assert p.positions('Anchor', 0) == dict(Force=1144, Hard=1080, Soft=1304)
    print('Checked query boundaries, retrieval visibility, paired mixtures, padding and budgets')
