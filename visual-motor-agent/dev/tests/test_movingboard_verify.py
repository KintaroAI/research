import numpy as np
import pytest

import movingboard as task
import movingboard_verify as audit
from movingboard_train import selection


def test_independent_moves_and_rendering():
    x = task.samples()
    audit.check_walk(x["starts"], x["actions"], x["counts"])
    for display in ("Off", "Speckled"):
        lit = display == "Speckled"
        m = audit.inspect_frames(x[display+"_0"][:36], x["starts"][:36], x["actions"][:36], lit)
        assert m["exact"].all()
        assert np.all(m["winner"] == lit) and np.all(m["bright"] == lit)
    bad = x["starts"].copy()
    bad[0, 2, 0] = (bad[0, 2, 0]+6) % 36
    with pytest.raises(ValueError):
        audit.check_walk(bad, x["actions"], x["counts"])


def test_rank_uses_uninterrupted_joint_not_final_board(tmp_path):
    for name in ("Noisy", "Ten"):
        d = tmp_path/name
        d.mkdir()
        (d/"vision_40000.pt").write_bytes(b"fixture")
        for sigma in (0, 25):
            x = np.full((1000, 792), 4, np.uint8)
            dim = np.zeros_like(x, bool)
            if name == "Noisy":
                x[8, :3] = 0
            elif sigma:
                dim[9, :4] = True
            np.savez_compressed(d/f"trace_Speckled_{sigma}.npz", exact_frames=x, command_correct=x == 4,
                                lit_below_threshold=dim)
    result = selection(tmp_path)
    assert result["winner"] == "Noisy"
    assert result["joint_throughout"] == {"Noisy": [789, 789], "Ten": [792, 788]}


def test_joint_gain_and_refresh():
    a = np.array([[4, 0, 1, 2], [3, 4, 2, 1], [0, 0, 3, 4]])
    old = {"joint": np.array([[True, True, False], [False, True, True]])}
    new = {"joint": np.array([[True, False, True], [True, True, True]])}
    r = audit.compare_pair(old, new, a)
    assert r["first_joint_by_refresh"]["refresh"] == dict(both=0, moving_only=1, static_only=1, neither=0)
    assert r["paired"]["joint"]["uninterrupted"] == dict(both=0, moving_only=2, static_only=1, neither=0)
