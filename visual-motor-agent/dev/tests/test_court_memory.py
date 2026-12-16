import numpy as np
import pytest

import court_memory as C


def test_missing_ball_and_gap_swaps():
    dist = np.ones((2, 4, 2))
    dist[0, 0, 1] = np.nan
    dist[0, 1, 1] = 4.
    found = np.isfinite(dist)
    found[0, 2, 1] = False
    for prefix in ("", "swap_", "reset_"):
        fields = dict(dist=dist, found=found, sq=np.full((4, 2), 4096.),
                      other_sq=np.array([[4096., 1.], [4096., 1.], [1., 1.], [1e5, 1.]]))
        a = {prefix+k:v for k,v in fields.items()}
        a["kinds"] = C.KINDS
        results = C.measure(a, prefix, False)
        checked = C.measure(a, prefix, True)
        for field in results:
            np.testing.assert_allclose(results[field], checked[field])
        np.testing.assert_allclose(results["ball"], [1., 1/3])
        np.testing.assert_allclose(results["paddle"], 1.)
        np.testing.assert_allclose(results["lost"], [0., 1/3])
        np.testing.assert_allclose(results["own"], [.5, 0.])


def test_exact_paired_counts_in_both_seeds():
    data = {}
    for arm in C.P.ARMS:
        data[arm+"_n"] = np.full((4, 2, 6, 5), 250.)
        data[arm+"_ball"] = np.full((4, 2, 6, 5), (10 if arm=="Carry" else 0)/250)
    data["Carry_ball"][0,:] = 0
    data["Carry_ball"][1,1,:,4] = 7/250
    data["Carry_ball"][1,1,0,3] = 0
    pairs = C.decisions(data)
    assert len(pairs) == 10
    assert pairs["Carry minus Recent ball gap 32"]["verdict"] == "ahead"
    assert pairs["Carry minus Recent ball gap 64"]["verdict"] == "unresolved"
    data["Single_n"][2, 0, 0, 0] = 249
    with pytest.raises(AssertionError):
        C.decisions(data)


def test_three_point_boundary_uses_integer_counts():
    data = {}
    for arm in C.P.ARMS:
        data[arm+"_n"] = np.full((4, 2, 6, 5), 250.)
        data[arm+"_ball"] = np.full((4, 2, 6, 5), 7/250)
    data["Carry_ball"][1:,:,3:,-1] = 22/250
    decision = C.decisions(data)["Carry minus Recent ball gap 64"]
    assert decision["verdict"] == "ahead"
    assert decision["omissions"] == ["ahead"]*3 + ["unresolved"]*3
