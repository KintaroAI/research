"""Task 00222. Denominators, grouping, probe separation and activity."""
import numpy as np
import pytest

import composite_tables as A


def test_equal_weighting_and_joint_denominators():
    n = (4, 6, 128, 3, 3)
    hit = np.ones(n, bool)
    eligible = hit.copy()
    # Recording 0 has half as many eligible objects in every scene.
    eligible[0, :, 64:] = False
    hit[0] = False
    hit[1, :, 0, 1, 1] = False
    cross = np.zeros(n[:-1], bool)
    cross[:, :, ::2] = True
    data = dict(hit=hit, eligible=eligible, found=hit, dist=np.where(hit, 0., 128.), free_hit=hit,
                cross=cross, joint=hit.all(-1), joint_eligible=eligible.all(-1),
                area=hit.astype(int)*49, rmse=np.zeros(n[:-1]))
    scores = A.groups(A.measures(data))
    for g in A.GROUPS:
        np.testing.assert_allclose(scores[g]["accuracy"], [.75, .75-1/1536, .75])
        np.testing.assert_allclose(scores[g]["joint"], [.75, .75-1/512, .75])
        np.testing.assert_allclose(scores[g]["clear"], [.75]*3)
        np.testing.assert_allclose(scores[g]["laws"][1], [.75, .75-1/512, .75])
    data["found"] = np.zeros(n, bool)
    with pytest.raises(ValueError):
        A.measures(data)


def test_pair_probe_balanced_and_excludes_calibration_recording():
    index = A.route_index()
    r, p, i, cell, law, shade = index
    for values in law, shade:
        for mask in r == 0, r != 0:
            assert np.ptp(np.bincount(values[mask])) == 0
    paths = np.zeros((4, 6, 128, 8, 16, 2), np.uint8)
    paths[..., 1] = 19
    stats = A.routing(paths, index)
    assert stats["law"] == stats["shade"] == 1/3
    assert np.isclose(stats["occupied"]["effective"], 2.)
    paths[r, p, i, 5, cell, 0] = law
    stats = A.routing(paths, index)
    assert stats["law"] == 1 and stats["shade"] == 1/3
    paths[r, p, i, 5, cell, 0] = shade
    stats = A.routing(paths, index)
    assert stats["law"] == 1/3 and stats["shade"] == 1
    paths[0, 0, 0, 0, 0] = 1
    with pytest.raises(ValueError):
        A.routing(paths, index)
