"""Court camera controls, masked ball positions and paired branch scores."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import camera_wm as C
import court_camera as E
import wm_measures as W


@pytest.fixture(scope="module")
def exam():
    return W.Exam(E.ENV, seed=1001, copies=2, ticks=335, starts=(63, 100, 165, 229))


def test_command_alignment_and_shared_observations(exam):
    with pytest.raises(ValueError, match="open court"):
        E.camera_path(SimpleNamespace(seed=W.FINAL_SEED))
    base, history, moves, offsets, pairs = E.prepare(exam)
    assert moves.shape == (8, 128, 2) and offsets.shape == (8, 104, 2)
    for i, (e, s) in enumerate(zip(base["e"], base["s"])):
        script = C.script(exam.T, [exam.seed, e, 183])
        full = script.cumsum(0)
        np.testing.assert_array_equal(moves[i], script[s-23:s+105])
        np.testing.assert_array_equal(offsets[i], full[s+1:s+105])
        np.testing.assert_array_equal(history[i], C.translate(exam.frames[e, s-23:s+1], full[s-23:s+1]))
        for dx, (plan, future) in zip((-1, 1), pairs):
            np.testing.assert_array_equal(plan[i, :24], moves[i, :24])
            travel = future[i] - full[s]
            assert (travel[:, 0] == dx * np.arange(1, 9)).all() and not travel[:, 1].any()


def test_perfect_camera_reverses_all_translations(exam):
    e, s = exam.regular()
    start = E.camera_path(exam)[1][e, s]

    class Ceiling:
        def forecast(self, frames, moves, horizon, shown):
            assert shown
            truth = exam.frames[e[:, None], s[:, None] + np.arange(1, horizon + 1)]
            offsets = start[:, None] + moves[:, 24:24+horizon].numpy().cumsum(1)
            return torch.from_numpy(C.translate(truth, offsets))

    a = E.score(Ceiling(), "Given", exam)
    assert not a["sq"].any() and not a["branch_sq"].any()
    assert (a["branch_other_sq"] > 0).all()
    dist, found, _ = W.read_things(exam, e, s, W.real(exam, e, s, 100)[0])
    idx = np.asarray(E.TICKS) - 1
    np.testing.assert_array_equal(a["dist"], dist[..., idx])
    np.testing.assert_array_equal(a["found"], found[..., idx])
    assert np.isnan(a["dist"][0]).any()
    assert "cdist" not in a
    for field in ("dist", "found"):
        for branch in a["branch_" + field]:
            np.testing.assert_array_equal(branch, a[field][..., :2])
    normal, paired = E.measure(a), E.measure(a, "branch_")
    np.testing.assert_array_equal(paired["n"], normal["n"][:2])
    np.testing.assert_array_equal(paired["own"], [1., 1.])


@pytest.mark.parametrize("arm", ["Silent", "Hidden"])
def test_no_command_controls_and_leak_detection(exam, arm):
    class Copy:
        def forecast(self, frames, moves, horizon, shown):
            assert shown == (arm == "Silent")
            return frames[:, -1:].expand(-1, horizon, -1, -1)

    a = E.score(Copy(), arm, exam)
    np.testing.assert_array_equal(E.measure(a, "branch_")["own"], [.5, .5])

    class Leak(Copy):
        def forecast(self, frames, moves, horizon, shown):
            out = super().forecast(frames, moves, horizon, shown).clone()
            out[:, 1, 0, 0] = (moves[:, 24, 0] > 0).byte()
            return out

    with pytest.raises(AssertionError, match="hidden plan"):
        E.score(Leak(), arm, exam)


def test_branch_denominators_and_ties():
    dist = np.zeros((2, 2, 3, 2))
    dist[:, 0, 0, :] = np.nan
    dist[0, 0, 1, :] = 3
    found = np.isfinite(dist)
    found[1, 0, 1] = False
    sq = np.ones((2, 3, 2)) * 4096
    a = dict(kinds=E.KINDS, branch_dist=dist, branch_found=found, branch_sq=sq, branch_other_sq=sq)
    scores = E.measure(a, "branch_")
    for key, value in dict(ball=.5, lost=.25, n=2, paddle=1., second_lost=0., rmse=1., own=.5, tie=1.).items():
        np.testing.assert_array_equal(scores[key], [value, value])


def test_decisions_compare_only_ball_and_check_is_lazy(tmp_path, monkeypatch):
    data = {a + "_ball": np.zeros((4, 2, 6, 6)) for a in E.ARMS}
    data["Given_ball"][:3, :, 2, 1] = .19
    data["Hidden_ball"][:, :, :, 2] = .04
    d = E.decisions(data)
    assert len(d) == 4
    assert d["Given minus Silent ball +8"]["verdict"] == "ahead"
    assert d["Given minus Hidden ball +8"]["omissions"] == ["ahead"] * 2 + ["unresolved"] + ["ahead"] * 3
    assert d["Given minus Silent ball +16"]["verdict"] == "unresolved"
    assert d["Given minus Hidden ball +16"]["verdict"] == "behind"
    calls = []
    monkeypatch.setitem(sys.modules, "court_camera_check", SimpleNamespace(check=calls.append))
    monkeypatch.setattr(sys, "argv", ["court_camera.py", "--out", str(tmp_path), "--check"])
    E.main()
    assert calls == [tmp_path]
