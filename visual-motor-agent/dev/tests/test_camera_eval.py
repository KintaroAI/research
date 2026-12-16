"""Check camera-time alignment, prediction isolation and the paired branch scores."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import camera_eval as E
import camera_wm as C
import wm_measures as W


@pytest.fixture(scope="module")
def exam():
    env = json.loads((Path(__file__).resolve().parents[1] / "configs/W1_discs.json").read_text())["env"]
    return W.Exam(env, seed=W.WORK_SEED, copies=2, starts=(23, 66), ticks=171)


def test_history_and_future_commands_do_not_use_future_pixels(exam):
    e, s = exam.regular()
    path = E.camera_path(exam)
    for i in range(exam.E):
        np.testing.assert_array_equal(path[0][i], C.script(exam.T, [1001, i, 183]))
    observed, commands, offsets = E.windows(exam, path, e, s)
    assert commands.shape == (4, 128, 2) and offsets.shape == (4, 104, 2)
    for i, (copy, start) in enumerate(zip(e, s)):
        np.testing.assert_equal(commands[i], path[0][copy, start - 23:start + 105])
        np.testing.assert_equal(offsets[i], path[1][copy, start + 1:start + 105])
        for j in range(24):
            t = start - 23 + j
            dx, dy = path[1][copy, t]
            np.testing.assert_equal(observed[i, j], np.roll(exam.frames[copy, t], (-dy, -dx), (0, 1)))
    before = exam.frames[0, 24:].copy()
    try:
        exam.frames[0, 24:] ^= 255
        altered = E.windows(exam, path, e[:1], s[:1])
        for expected, got in zip((observed, commands, offsets), altered):
            np.testing.assert_array_equal(expected[:1], got)
    finally:
        exam.frames[0, 24:] = before


def test_branch_starts_from_current_camera_position(exam):
    path = E.camera_path(exam)
    e, s = exam.regular()
    left, right = [E.windows(exam, path, e, s, 8, dx) for dx in (-1, 1)]
    np.testing.assert_array_equal(left[0], right[0])
    np.testing.assert_array_equal(left[1][:, :24], right[1][:, :24])
    for (_, moves, future), sign in zip((left, right), (-1, 1)):
        assert (moves[:, 24:, 0] == sign).all() and not moves[:, 24:, 1].any()
        displacement = future - path[1][e, s][:, None]
        assert (displacement[..., 0] == sign * np.arange(1, 9)).all()
        assert not displacement[..., 1].any()


def test_perfect_camera_frames_recover_the_world(exam):
    e, s = exam.regular()
    start = E.camera_path(exam)[1][e, s]

    class Ceiling:
        def forecast(self, frames, moves, horizon, shown):
            assert shown and frames.shape == (4, 24, 64, 64)
            x = exam.frames[e[:, None], s[:, None] + np.arange(1, horizon + 1)]
            offsets = start[:, None] + moves[:, 24:24+horizon].numpy().cumsum(1)
            return torch.from_numpy(C.translate(x, offsets))

    a = E.score(Ceiling(), "Given", exam)
    assert not a["sq"].any() and not a["branch_sq"].any()
    assert (a["branch_other_sq"] > 0).all()
    assert a["dist"].shape == (4, 4, 6) and a["branch_dist"].shape == (2, 4, 4, 2)
    truth, _ = W.real(exam, e, s, 100)
    d, found, _ = W.read_things(exam, e, s, truth)
    np.testing.assert_array_equal(a["dist"], d[..., np.asarray(E.TICKS) - 1])
    np.testing.assert_array_equal(a["found"], found[..., np.asarray(E.TICKS) - 1])
    np.testing.assert_array_equal(a["branch_dist"][0], a["dist"][..., :2])
    np.testing.assert_array_equal(a["branch_dist"][1], a["dist"][..., :2])
    np.testing.assert_equal(E.measure(a, "branch_")["own"], [1., 1.])


@pytest.mark.parametrize("arm", ["Hidden", "Silent"])
def test_channel_off_controls_must_ignore_every_branch_command(exam, arm):
    class Copy:
        def forecast(self, frames, moves, horizon, shown):
            assert shown == (arm == "Silent")
            return frames[:, -1:].expand(-1, horizon, -1, -1)

    a = E.score(Copy(), arm, exam)
    np.testing.assert_array_equal(a["branch_sq"], a["branch_other_sq"][::-1])
    np.testing.assert_equal(E.measure(a, "branch_")["own"], [.5, .5])

    class Leak(Copy):
        def forecast(self, frames, moves, horizon, shown):
            out = super().forecast(frames, moves, horizon, shown).clone()
            out[:, 1, 0, 0] = (moves[:, 24, 0] > 0).byte()
            return out

    with pytest.raises(AssertionError, match="hidden plan"):
        E.score(Leak(), arm, exam)


def test_ties_and_unequal_blind_pairs():
    own = np.array([[[1, 3]], [[1, 2]]])
    E.check_blind(own, own[::-1])
    with pytest.raises(AssertionError):
        E.check_blind(own, own)


def test_paired_rule_at_eight_and_sixteen_only():
    data = {a + "_" + k: np.zeros((4, 2, 6, 6)) for a in E.ARMS for k in ("food", "centre")}
    data["Given_food"][:3, :, 2, 1] = 93 / 512
    data["Hidden_centre"][:, :, :, 2] = .04
    d = E.decisions(data)
    assert len(d) == 8
    assert d["Given minus Silent food +8"]["verdict"] == "ahead"
    assert d["Given minus Hidden food +8"]["omissions"] == ["ahead"] * 2 + ["unresolved"] + ["ahead"] * 3
    assert d["Given minus Silent food +16"]["verdict"] == "unresolved"
    assert d["Given minus Hidden centre +16"]["verdict"] == "behind"
