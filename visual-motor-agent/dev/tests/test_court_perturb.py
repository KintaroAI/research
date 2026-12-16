import numpy as np
import court_perturb as C


def test_masked_and_jittered_court_inputs():
    d = np.ones((3, 2, 4, 3, 2, 256, 2))
    f = np.ones_like(d, dtype=bool)
    sq = np.full((3, 2, 4, 3, 256, 2), 4096)
    d[:, :, 0, :, 0, :, 0] = np.nan
    f[:, :, 0, :, 0, :, 0] = False
    d[0, :, 1, 1, 0, :, 0] = 4.
    f[2, :, 2, 2, 0, :, 0] = False
    sq[0, :, :, 2] *= 9
    scores = C.summarize(dict(dist=d, found=f, sq=sq))
    np.testing.assert_array_equal(scores['n'][0, 0, 0], [768, 1024])
    np.testing.assert_allclose(scores['ball'][0, 1, 1], [2/3, 1.])
    np.testing.assert_allclose(scores['ball_change'][2, 0, 2], [-1/3, 0.])
    np.testing.assert_allclose(scores['ball_vs_eight'][1, 0, 1], [1/3, 0.])
    assert (scores['paddle'] == 1.).all()
    np.testing.assert_allclose(scores['rmse_vs_eight'][1, 0, 2], -2.)
    rows = [line for line in C.report(scores).splitlines() if line.startswith('|')]
    assert len(rows) == 38 and all(row.count('|') == 15 for row in rows)


def test_clean_records_and_hashes_before_saving(tmp_path):
    import hashlib
    draws = []
    for seed in C.EXAMS.values():
        r = C.R.fixed_draws(seed, 256)
        draws.append([hashlib.sha256(r[k].numpy()).hexdigest() for k in ('mask','jitter')])
    d = np.ones((3, 2, 4, 3, 2, 256, 2))
    f = np.ones_like(d, dtype=bool)
    sq = np.full((3, 2, 4, 3, 256, 2), 4096.)
    data = dict(e=np.arange(256), s=np.arange(256), kinds=C.KINDS)
    values = dict(**data, dist=d, found=f, sq=sq, draw_sha256=np.array(draws))
    for name in C.EXAMS:
        p = tmp_path/'exams'/name
        p.mkdir(parents=True)
        for arm in C.R.ARMS:
            for j in [1,2]:
                np.savez(p/f"{arm}_s{j}_60000.npz", **data, dist=d[0,0,0,0], found=f[0,0,0,0],
                         available=f[0,0,0,0], sq=sq[0,0,0,0])
    C.check(values, C.summarize(values), tmp_path, tmp_path)
