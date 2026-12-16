"""CPU stand-ins for the scripted camera controls on the court."""
import numpy as np
import pytest

pytest.importorskip("torch")
import camera_wm as A
import court_camera_check as K


def test_model_and_script_identities():
    for arm, commands in (("Silent", 0), ("Given", 1)):
        source, module, passes, cfg = K.Q.settings(arm)
        assert (source, module, passes) == (arm, "camera_wm", 1)
        assert cfg == dict(K.Q.settings("Eight")[3], commands=commands)
    for seed in ([1, 183], [2, 183], [1001, 6, 183], [3002, 0, 183]):
        np.testing.assert_array_equal(K.script(2300, seed), A.script(2300, seed))


def sample():
    d = np.array([[[np.nan, 0], [0, np.nan], [2, 3]],
                  [[0, 3], [0, 3], [1, 0]]], float)
    found = np.isfinite(d)
    found[0, 1, 0] = False
    # On branch two the third ball at tick two is now close enough.
    dist = np.stack([d, d])
    dist[1, 0, 2, 1] = 1
    sq = np.array([[[1., 0], [1, 1], [1, 1]], [[1, 0], [3, 1], [3, 1]]]) * 4096
    a = dict(kinds=np.array(["ball", "paddle"]), dist=d, found=found, sq=np.full((3, 2), 4096),
             branch_dist=dist, branch_found=np.stack([found, found]), branch_sq=sq,
             branch_other_sq=sq[::-1].copy())
    return a, np.isfinite(d)


def test_missing_ball_and_branch_pooling():
    a, active = sample()
    row = K.measure(a, active)
    assert row["ball"] == [.5, .5] and row["lost"] == [.5, 0]
    assert row["paddle"] == [1., 1/3] and row["second_lost"] == [0., 0.]
    assert row["rmse"] == [1., 1.]
    pair = K.measure(a, active, branch=True, blind=True)
    np.testing.assert_array_equal(pair["n"], [2, 2])
    np.testing.assert_array_equal(pair["ball"], [.5, .75])
    np.testing.assert_array_equal(pair["tie"], [1/3, 1])
    np.testing.assert_array_equal(pair["own"], [.5, .5])
    np.testing.assert_allclose(pair["rmse"], [np.sqrt(10/6), np.sqrt(4/6)])
    a["branch_other_sq"] = a["branch_sq"] + 5
    np.testing.assert_array_equal(K.measure(a, active, branch=True)["own"], [1., 1.])


def test_blind_identity_is_per_start_not_an_overall_average():
    a, active = sample()
    a["branch_other_sq"] = np.roll(a["branch_other_sq"], 1, axis=1)
    with pytest.raises(AssertionError):
        K.measure(a, active, branch=True, blind=True)


def test_eligibility_applies_to_each_direction():
    a, active = sample()
    a["branch_found"][1, 0, 0, 0] = True
    with pytest.raises(ValueError):
        K.measure(a, active, branch=True)
    a["branch_dist"][1, 0, 0, 0] = 0
    with pytest.raises(AssertionError):
        K.measure(a, active, branch=True)
