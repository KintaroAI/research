"""Task 00325. Match causal prefixes, every neural update and sustained passes."""
import numpy as np
import pytest

import ongoing_check as C


def test_keys_cannot_use_probe_target_or_wrap(monkeypatch):
    # The final 8 observations may influence a mark but cannot enter any key.
    monkeypatch.setattr(C.S, "lag", lambda x: x)
    clips = np.arange(141)
    actual = np.stack(list(C.keys(clips)))
    assert actual.shape == (104, 6)
    np.testing.assert_array_equal(actual[0], [6, 10, 14, 18, 22, 26])
    np.testing.assert_array_equal(actual[-1], [109, 113, 117, 121, 125, 129])
    np.testing.assert_array_equal(np.diff(actual, axis=0), 1)


def test_waiting_commits_fallback_while_provisional_keeps_only_neural_update():
    chosen = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [0, 1, 1, 0]], np.uint8)
    held = np.zeros_like(chosen, bool)
    held[1:, 1] = True
    x = np.array([[1.], [2.], [4.], [8.]])
    sums, counts = C.accumulate(iter(x), chosen, held, 1, (0, 38, 39, 41))
    assert not sums[:, 0].any() and not counts[:, 0].any()
    np.testing.assert_array_equal(counts[:, 1, 0], [1, 1, 1])
    np.testing.assert_array_equal(sums[:, 2, :, 0], [[1, 2, 0], [3, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(sums[:, 3, :, 0], [[9, 6, 0], [11, 4, 0], [9, 4, 0]])
    np.testing.assert_array_equal(counts[:, 3], [[2, 2, 0], [3, 1, 0], [2, 1, 0]])
    with pytest.raises(ValueError):
        C.accumulate(iter(np.vstack([x, x])), chosen, held, 1, (0, 41))


def test_replay_includes_earliest_completed_update_and_both_checkpoints(monkeypatch):
    movie = np.arange(48000, dtype=np.float32)
    choices = np.zeros(47963, np.uint8)
    choices[518:] = 1
    loss = np.column_stack((movie[6:-31], movie[37:]))
    initial = (np.zeros((3, 1)), np.zeros((3, 2, 1)), np.full(3, 900480))

    def step(codec, net, base, ids, state, x, lr, device):
        values, m, clock = state
        n = len(x)-31
        assert values[0] == clock-900480
        return values+n, m+2*n, np.column_stack((x[:-31], x[31:]))

    monkeypatch.setattr(C.T.P, "replay", step)
    states = {}
    for t, amounts in ((500, [463, 0, 0]), (1000, [518, 445, 0])):
        n = np.asarray(amounts)
        states[t] = (n[:, None].astype(float), np.tile(n[:, None, None], (1, 2, 1))*2., 900480+n)
    args = None, None, None, None, initial, movie, choices, loss, states, .0003
    C.replay(*args)
    loss[962, 0] = 0
    with pytest.raises(AssertionError):
        C.replay(*args)


def test_common_prefix_includes_one_and_provisional_at_1000(tmp_path):
    choices, states, costs = {}, {}, {}
    for arm in C.ARMS:
        d = tmp_path/arm
        d.mkdir()
        slots = np.zeros(3000, np.uint8)
        slots[518:] = 0 if arm == "Wait24" else 1
        slots[2484:] = 2 if arm == "One" else 1
        choices[arm] = dict(chosen=slots)
        costs[arm] = slots.astype(np.float32)
        states[arm] = {t: (slots[:C.updates(t)],) for t in (0, 500, 1000)}
        for t in (0, 500):
            np.savez(d/f"test_{t}.npz", sample=slots[:C.updates(t)])
    result = C.common(tmp_path, choices, states, costs)
    assert result == dict(One_Wait24=556, One_Provisional=2522, Wait24_Provisional=556)
    costs["Provisional"][2483] = 8
    with pytest.raises(AssertionError):
        C.common(tmp_path, choices, states, costs)


def test_late_dip_invalidates_advance_even_after_first_pass():
    def row(t):
        pct = dict(A=90 if t != 500 else 83, D=80 if t >= 3000 else 10,
                   joint=60 if t >= 3000 else 7, Discs=45)
        return dict(auto=pct, passed=t >= 3000)

    rows = {str(t): row(t) for t in C.SAVES}
    chosen = np.zeros(47963, np.uint8)
    result = C.summarize(rows, chosen)
    assert result["advance"] and result["first_sustained"] == 3000 and result["failed"] == [0, 500]
    assert result["worst_through_d"]["A"] == dict(drop=7, tick=500)
    rows["36000"]["auto"]["Discs"] = 44.99
    with pytest.raises(ValueError):
        C.summarize(rows, chosen)
    rows["36000"]["passed"] = False
    result = C.summarize(rows, chosen)
    assert not result["advance"] and result["first_pass"] == 3000 and result["first_sustained"] == 48000
    rows["48000"] = row(0)
    assert C.summarize(rows, chosen)["first_sustained"] is None
