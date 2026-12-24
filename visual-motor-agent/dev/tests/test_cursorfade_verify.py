"""CPU checks for task 00436. No model or recordings are required."""
import json

import numpy as np
import pytest

import cursorfade_verify as check

KEYS = np.arange(36*36).reshape(36, 36)
STARTS = [(1, 8, 10, 11), (3, 4, 5, 6)]


def test_visit_decay_latest_successor_and_current_state():
    # The latest Right from A went to C. The earlier A to B transition is obsolete.
    scores = check.familiarity(list("ABACCA"), [b"R", b"D", b"R", b"U", b"U"])
    np.testing.assert_array_equal(scores, [0., 0., 0., 2**(-2/4)+2**(-1/4), 0.])
    # B appeared four steps ago and the current board was also visited once before.
    scores = check.familiarity(list("ABCCCA"), [b"L", b"D", b"U", b"U", b"U"])
    assert scores[2] == .5
    assert check.familiarity(["A", "A"], [b"U"])[0] == 1+2**(-1/4)
    assert not check.familiarity(["A", "A"], [b"?"]).any()
    assert check.choose(np.array([.25, .25, 0., 0., 0.])) == b"?"


def test_alternatives_follow_actual_action_and_clear_on_reset():
    scores = np.array([[.9, .65, .2, .1, .1]])
    stalled = check.trajectory(scores, "Stuck", STARTS, [b"U"], KEYS)
    rescue = check.trajectory(scores, "Rescue", STARTS, [b"U"], KEYS)
    assert stalled["familiarity"][0, 0] == rescue["familiarity"][0, 0] == 1+2**(-1/4)
    assert stalled["actions"].item() == b"U" and stalled["repeated"].item()
    assert rescue["actions"].item() == b"D" and rescue["after"].tolist() == [[7, 8]]
    assert not rescue["repeated"].item() and not rescue["update"].item()
    # The twelfth blocked action ended the current episode.
    fresh = check.trajectory(scores, "Fade", STARTS, [b"U"]*12, KEYS)
    assert fresh["reset"].item() and fresh["before"].tolist() == [[3, 4]]
    assert not fresh["familiarity"].any() and fresh["actions"].item() == b"U"
    assert fresh["update"].item()


def test_realized_successor_and_episode_reset_after_two_clicks():
    # Right, Click, Left, Click. The last board repeats even though the next episode resets.
    data = check.trajectory(np.eye(5)[[3, 4, 2, 4, 1]], "Slow",
                            [(1, 2, 1, 2), STARTS[0]], [], KEYS)
    assert data["reset"].tolist() == [True, False, False, False, True]
    assert data["repeated"].tolist() == [False, False, False, True, False]
    assert data["after"].tolist() == [[2, 2], [2, 1], [1, 1], [1, 2], [7, 8]]
    assert not data["familiarity"].any()


def test_full_trajectory_rejects_false_familiarity(monkeypatch):
    monkeypatch.setattr(check, "SHORT", 50003)
    scores = np.tile(np.array([.9, .65, .2, .1, .1], np.float32), (3, 1))
    data = check.trajectory(scores.astype(float), "Rescue", STARTS, [], KEYS)
    data.update(squares=np.broadcast_to(scores[:, None, :, None, None], (3, 4, 5, 8, 8)),
                errors=np.full((3, 3), .1, np.float32))
    signals = check.base.lights(3)
    check.stream(data, "Rescue", STARTS, [], KEYS, signals)
    data["familiarity"][1, 0] -= 1
    with pytest.raises(ValueError, match="familiarity"):
        check.stream(data, "Rescue", STARTS, [], KEYS, signals)


def test_matching_prefix_and_saves():
    base = dict(actions=np.frombuffer(b"UUU", "S1"), squares=np.zeros((3, 4)),
                after=np.zeros((3, 2)), errors=np.zeros((3, 3)))
    other = {k: v.copy() for k, v in base.items()}
    ref = ({50000: "same", 50003: "w"}, {50001: "m", 50002: "m2"})
    assert check.paired(base, other, ref, ref) is None
    changed = (ref[0], {50001: "m", 50002: "wrong"})
    with pytest.raises(ValueError, match="state"):
        check.paired(base, other, ref, changed)
    other["actions"][1] = b"D"
    other["after"][1] = 7
    assert check.paired(base, other, ref, changed) == 50002
    other["squares"][1] = 1
    with pytest.raises(ValueError, match="squares"):
        check.paired(base, other, ref, changed)


@pytest.mark.parametrize("arm", ("Slow", "Rescue"))
def test_states_and_clock(tmp_path, arm, monkeypatch):
    monkeypatch.setattr(check, "WIDTH", 2)
    (tmp_path/"weights").mkdir()
    saved = {50000: np.zeros(2, np.float32), 100000: np.ones(2, np.float32)}
    trained = arm == "Slow"
    ticks = check.TICKS if trained else (56000,)
    for t in sorted({50000, *ticks}):
        vector = np.full(2, t-50000 if trained else 1, np.float32)
        np.save(tmp_path/f"weights/{t}.npy", vector)
        (tmp_path/f"state_{t}.json").write_text(json.dumps(dict(tick=t, sha256=check.digest(vector))))
    if trained:
        (tmp_path/"optimizer").mkdir()
        for t in check.OPTIMIZER:
            w = np.full(2, t-50000, np.float32)
            np.savez(tmp_path/f"optimizer/{t}.npz", weights=w, m=w, v=w, steps=np.int64(t+100000))
    info = dict(number=421, arm=arm, lr=3.e-6 if trained else 0., updates=100000 if trained else 0,
                clock=250000 if trained else 200000, start=50000, end=ticks[-1], ticks=list(ticks),
                parent=check.SOURCE, loops=check.LOOPS, vision=check.V.shared_vision.SHA256,
                alpha=check.ALPHA[arm], half_life=4, sha256=check.digest(vector), device="4090")
    (tmp_path/"info.json").write_text(json.dumps(info))
    check.snapshots(tmp_path, arm, saved)
    if trained:
        np.savez(tmp_path/"optimizer/150000.npz", weights=w, m=w, v=w, steps=np.int64(150000))
        with pytest.raises(ValueError, match="clock"):
            check.snapshots(tmp_path, arm, saved)
    else:
        np.save(tmp_path/"weights/56000.npy", np.zeros(2, np.float32))
        with pytest.raises(ValueError, match="parent weights"):
            check.snapshots(tmp_path, arm, saved)
