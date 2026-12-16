"""Task 00175. Test independent exam and seed requirements, save sensitivity and subsets."""
import numpy as np
import pytest

import forecast_tables as T


def reading():
    shape = (4, 2, 5)
    a = dict(kinds=np.array(["food", "poison", "food", "poison"]),
             rad=np.array([[9, 10], [5, 7], [10, 11], [6, 6.5]]),
             sq=np.full((2, 5), 4 * 4096), zero_sq=np.full((2, 5), 9 * 4096),
             unique=np.array(2), spread=np.array(0.5))
    for k in ("dist", "cdist", "area", "zero_dist", "line_dist", "along", "aside"):
        a[k] = np.zeros(shape)
    for k in ("found", "cfound", "zero_found", "straight"):
        a[k] = np.ones(shape, bool)
    return a


def test_conditional_discs_and_zeros():
    a = reading()
    a["dist"][0, 0, :3] = [2, 3, 2]
    a["found"][2, 1, :] = False
    a["straight"][0, 0, 1] = False
    a["cfound"][:] = False
    a["line_dist"][0, 0, 0] = 5
    r = T.measure(a)
    assert r["food"].tolist() == [.75, .5, .75, .75, .75]
    np.testing.assert_equal(r["poison"], np.ones(5))
    assert r["small"].tolist() == [1, 0, 1, 1, 1]
    assert (r["large"] == 2/3).all()
    assert r["turn"][1] == 0 and np.isnan(r["turn"][0])
    assert r["straight"][1] == 2/3
    assert np.isnan(r["area"]).all() and not r["centre"].any()
    assert (r["rmse"] == 2).all() and (r["still_rmse"] == 3).all()
    assert r["line"][0] == .75 and r["still"][0] == 1


def test_paired_saves_and_both_seeds_on_same_exams():
    shape = (4, 2, 12, 5)
    data = {arm: {key: np.zeros(shape) for key in ("food", "centre")} for arm in ("A", "B")}
    data["B"]["food"][:, :, :6, :] = 1
    x = data["A"]["food"]
    x[:3, :, -1, 0] = .19
    x[:3, 0, -6:, 1] = .15
    x[1:, 1, -6:, 1] = .15
    d = T.decisions(data, ["A:B"])
    a = d["A minus B food +8"]
    assert a["verdict"] == "ahead" and a["omissions"] == ["ahead"] * 5 + ["unresolved"]
    assert d["A minus B food +16"]["verdict"] == "unresolved"
    assert d["A minus B centre +8"]["verdict"] == "unresolved"
    with pytest.raises(ValueError):
        T.decisions(data, ["B:B"])


def test_reference_roots(tmp_path):
    assert T.parse_roots(tmp_path, ["Eight=/archive", "Two"]) == {"Eight": T.Path("/archive"), "Two": tmp_path}
    with pytest.raises(ValueError):
        T.parse_roots(tmp_path, ["Eight", "Eight=/archive"])
