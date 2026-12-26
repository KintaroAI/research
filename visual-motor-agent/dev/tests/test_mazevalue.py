"""Checks for event order and the fit on returns from the same starting board."""
import numpy as np
import mazevalue as v


def test_first_click_cuts_off_future_targets():
    a = np.array([[[0, 4, 0, 1], [1, 0, 4, 3], [2, 3, 4, 1], [3, 1, 3, 4], [4, 0, 4, 1]]])
    c = np.array([[[2, 7, 8, 9], [14, 8, 8, 9], [-1, 8, 8, 14], [8, 8, 8, 8], [8, 2, 8, 2]]])
    x = v.features(np.array([[8, 2, 0]]), a, c, np.full_like(c, 2)).reshape(5, 4, 7)
    assert x[0, 0].tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert x[0, 1, 0] == 1 and not x[0, 2:].any()
    assert x[1, 1, 4] == x[1, 2, 1] == 1
    assert x[2, :2, 2].sum() == 2
    assert x[3, :, 3].sum() == 3
    assert x[4, 0, 1] == x[4, 2, 0] == 1


def test_discount_and_centering():
    np.testing.assert_allclose(v.returns(np.array([0, 1, 2, 32])), [0, 1, .95, .95**31])
    rng = np.random.default_rng(2)
    x = rng.normal(size=(10, 5, 28))
    y = rng.normal(size=(10, 5))
    w = v.fit(x, y)
    np.testing.assert_allclose(v.fit(x+np.arange(10)[:, None, None], y-17), w, atol=1e-12)
    np.testing.assert_allclose(v.scores(x, w).sum(1), 0, atol=5e-7)
    assert v.scores(x, w).dtype == np.float32
