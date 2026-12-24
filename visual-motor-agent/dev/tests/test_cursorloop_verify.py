"""Task 00435. Small CPU fixtures for inhibition, loop gates and paired training checks."""
import json

import numpy as np
import pytest

import cursorloop_verify as check


def test_try_competition_ties_and_exhaustion():
    scores = np.array([3., 2., 2., 2., 2.])
    used = set()
    assert [check.choose(scores, used, True) for _ in range(6)] == [
        (b"U", c) for c in (b"U", b"D", b"L", b"R", b"C", b"U")]
    assert check.choose(np.ones(5), used, True) == (b"?", b"?")
    assert used == {0}
    assert check.choose(scores, used, False) == (b"U", b"U")


def test_carry_attempts_until_reset_and_repeat_detection():
    # From the upper edge, a blocked Up has already occurred once before the fork.
    keys = np.arange(36*36).reshape(36, 36)
    levels = np.array([[4., 3., 2., 1., 0.]])
    starts = [(1, 8, 10, 11), (1, 8, 10, 11)]
    probe = check.trajectory(levels, True, starts, [b"U"], keys)
    assert probe["before"].tolist() == [[1, 8]]
    assert probe["actions"].tolist() == [b"D"]
    assert not probe["reset"][0] and not probe["repeated"][0]
    probe = check.trajectory(levels, True, starts, [b"U"]*12, keys)
    assert probe["reset"][0] and probe["repeated"][0] and probe["actions"][0] == b"U"
    levels = np.eye(5)[[3, 2, 3, 3, 4]]
    probe = check.trajectory(levels, False, starts, [], keys)
    assert probe["repeated"].tolist() == [False, True, True, False, True]


def test_goal_replacement_reset_and_expected_update_masks(monkeypatch):
    keys = np.arange(36*36).reshape(36, 36)
    starts = [(1, 2, 1, 2), (3, 4, 5, 6)]
    levels = np.eye(5)[[3, 4, 2, 4, 3]]
    row = check.trajectory(levels, False, starts, [], keys)
    assert row["after"].tolist() == [[2, 2], [2, 1], [1, 1], [1, 2], [4, 4]]
    assert row["reset"].tolist() == [True, False, False, False, True]
    assert row["repeated"].tolist() == [False, False, False, True, False]
    monkeypatch.setattr(check, "START", 54271)
    for arm in check.ARMS:
        expected = "11111"
        if arm in ("Stuck", "Escape", "Frozen"):
            expected = "00000"
        if arm in ("Both", "Rest"):
            expected = "11101"
        if arm in ("Hold", "Skip"):
            expected = "11000" if arm == "Hold" else "11011"
        result = check.updates(arm, row["repeated"])
        assert result.tolist() == [x == "1" for x in expected]


def test_stream_and_command_contribution():
    starts = [(1, 8, 10, 11)]
    keys = np.arange(36*36).reshape(36, 36)
    levels = np.array([[.9, .5, .2, .1, .1]], np.float32)
    data = check.trajectory(levels, False, starts, [], keys)
    data.update(update=np.ones(1, bool), squares=np.broadcast_to(levels[:, None, :, None, None],
                (1, 4, 5, 8, 8)), errors=np.array([[.02, .03, .01]], np.float32))
    lights = check.lights(1)
    loss = check.check_stream(data, "Normal", starts, [], keys, lights)
    blank = 48/255
    expected = ((.9-225/255)**2*.75+(.9-blank)**2*.25+((levels[0, 1:]-blank)**2).sum())/128
    assert np.isclose(loss[0], expected)
    masked = dict(data, errors=data["errors"].copy())
    masked["errors"][0, 1] -= loss[0]
    assert check.paired("Mask", masked, {}, data, {}, loss) == check.START
    with pytest.raises(ValueError, match="masked"):
        check.paired("Mask", data, {}, data, {}, loss)
    data["actions"][0] = b"L"
    with pytest.raises(ValueError, match="actions"):
        check.check_stream(data, "Normal", starts, [], keys, lights)


def test_inhibit_compares_raw_forecast_through_first_override():
    def sample(end):
        return dict(actions=np.frombuffer(b"UL"+end, "S1"), squares=np.zeros((3, 2)),
                    before=np.zeros((3, 2)), errors=np.zeros((3, 3)), reset=np.zeros(3),
                    update=np.ones(3, bool), proposed=np.frombuffer(b"ULU", "S1"))
    altered, base = sample(b"C"), sample(b"U")
    altered["errors"][-1] = .02
    assert check.paired("Try", altered, {}, base, {}, None) == check.START+2
    altered["squares"][-1] = .5
    with pytest.raises(ValueError, match="squares"):
        check.paired("Try", altered, {}, base, {}, None)


@pytest.mark.parametrize("arm", ("Hold", "Stuck", "Skip"))
def test_optimizer_clock_and_frozen_weights(arm, tmp_path, monkeypatch):
    monkeypatch.setattr(check, "WIDTH", 2)
    (tmp_path/"weights").mkdir()
    gate = check.updates(arm, np.zeros(6000, bool))
    saved = {50000: np.zeros(2, np.float32), 100000: np.ones(2, np.float32)}
    inherited = 100000 if arm == "Stuck" else 50000
    for t in (50000, 54273, 54274, 56000):
        vector = saved[inherited]+np.float32(gate[:t-50000].sum())
        np.save(tmp_path/f"weights/{t}.npy", vector)
    info = dict(number=420, arm=arm, parent=check.SOURCE, vision=check.V.shared_vision.SHA256,
                lr=check.rate(arm), start=50000, end=56000, updates=int(gate.sum()),
                clock=100000+inherited+int(gate.sum()), ticks=[56000], sha256=check.digest(vector),
                device="4090")
    (tmp_path/"info.json").write_text(json.dumps(info))
    check.weights(tmp_path, arm, saved, gate)
    np.save(tmp_path/"weights/54274.npy", -np.ones(2, np.float32))
    with pytest.raises(ValueError, match="weight change"):
        check.weights(tmp_path, arm, saved, gate)
