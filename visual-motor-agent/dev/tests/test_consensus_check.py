"""Task 00318. Check clocks, votes, causal replay and the primary retention criterion."""
import numpy as np
import pytest
import torch

import consensus_check as C


def test_flags_require_four_strict_wins_and_single_uses_first():
    loss = np.full((4, 7, 2), .25, np.float32)
    loss[1, :3, 1] = .26
    loss[2, 3:, 0] = .26
    loss[3, :4, 1] = .26
    votes, flags = C.flags(loss, .5)
    np.testing.assert_array_equal(votes.sum(1), [0, 3, 4, 4])
    np.testing.assert_array_equal(flags, [[0, 1, 0, 1], [0, 0, 1, 1]])
    loss[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        C.flags(loss, .5)


def test_seven_shifted_probes_use_only_six_clips_and_compare_next_two():
    class Predictor:
        def ahead_block(self, prefix):
            assert prefix.shape[1] == 6
            return torch.tensor([4., 8.]).reshape(1, 2, 1, 1, 1)

    class Model:
        predictor = Predictor()

        def codes(self, frames):
            return frames[:, ::4, None].float()

        def paint(self, y):
            return y.squeeze(-1).repeat_interleave(4, dim=1)/255

    frames = torch.arange(38, dtype=torch.uint8).view(1, 38, 1, 1)
    for start in range(7):
        prefix, loss = C.probe(Model(), frames[:, start:start+32])
        np.testing.assert_array_equal(prefix.flatten(), np.arange(start, start+24, 4))
        assert loss[0, 0] == 0
        assert loss[0, 1] == pytest.approx(3.5/255**2)


def test_recruitment_changes_with_votes_but_open_choices_ignore_marks():
    features = np.eye(3)[[0, 0, 2]]
    cases = {"A": np.eye(3)}
    saves = (0, 500, 1000, 1500)
    single = C.select(features, cases, np.array([0, 1, 0], bool), saves)
    seven = C.select(features, cases, np.zeros(3, bool), saves)
    np.testing.assert_array_equal(single["chosen"], [0, 1, 2])
    np.testing.assert_array_equal(seven["chosen"], [0, 0, 1])
    np.testing.assert_array_equal(single["counts"][-1], [1, 1, 1])
    np.testing.assert_array_equal(seven["counts"][-1], [2, 1, 0])
    np.testing.assert_array_equal(single["A_route"][0], [0, 0, 0])
    np.testing.assert_array_equal(single["A_route"][-1], [0, 0, 2])
    np.testing.assert_array_equal(seven["A_route"][-1], [0, 0, 1])


def test_schedule_preserves_reference_plus_both_sides_of_every_change():
    assert C.schedule([]) == C.W.SAVES
    times = C.schedule([715, 716, 1057])
    assert set(C.W.SAVES) <= set(times)
    assert set(times)-set(C.W.SAVES) == {357500, 358000, 358500, 528500, 529000}


def test_packed_state_must_start_at_parent_clock_and_leave_idle_moments_unchanged(tmp_path):
    base = dict(weights=torch.arange(4).float(), moments=torch.ones(2, 4), updates=900480)
    ids, chosen = np.array([0, 3]), np.array([1], np.uint8)
    values = np.tile(np.array([0., 3.], np.float32), (3, 1))
    moments = np.ones((3, 2, 2), np.float32)
    steps = np.full(3, 900480, np.int64)

    def save(tick):
        np.savez(tmp_path/f"{tick}.npz", values=values, moments=moments, steps=steps, indices=ids)

    save(0)
    steps[1] += 463
    values[1] += 1
    moments[1] += 1
    save(500)
    C.states(tmp_path, base, ids, chosen, (0, 500))
    steps[1] += 6
    save(500)
    with pytest.raises(AssertionError):
        C.states(tmp_path, base, ids, chosen, (0, 500))
    steps[1] -= 6
    moments[0, 0, 0] = 10
    save(500)
    with pytest.raises(AssertionError):
        C.states(tmp_path, base, ids, chosen, (0, 500))


def test_dispute_updates_exactly_windows_6_through_468(monkeypatch):
    def replay(codec, net, base, ids, start, movie, lr):
        assert start == (2, 5, 9)
        np.testing.assert_array_equal(movie, np.arange(6, 500))
        return np.int64(7), np.int64(8), np.column_stack((movie[:-31], movie[31:]))

    monkeypatch.setattr(C.P, "replay", replay)
    states = {0: np.array([[1, 2], [4, 5], [3, 9]]), 500: np.array([[1, 7], [4, 8], [3, 472]])}
    losses = np.column_stack((np.arange(6, 469), np.arange(37, 500)))[None]
    args = (None, None, None, None, states, np.array([1]), losses, .0003, np.arange(500), 0)
    C.dispute(*args)
    losses[0, -1] = 0
    with pytest.raises(AssertionError):
        C.dispute(*args)


def test_prefix_verifies_final_common_reading_but_skips_disputed_updates(tmp_path):
    losses, selections, states = {}, {}, {}
    for i, arm in enumerate(C.ARMS):
        (tmp_path/arm).mkdir()
        np.savez(tmp_path/arm/"test_500.npz", z=np.arange(3))
        losses[arm] = np.array([0, i])
        selections[arm] = dict(chosen=np.array([0, i]), sums=np.array([0, i]))
        states[arm] = {500: (np.arange(2),), 1000: (np.array([i]),)}
    args = (tmp_path, losses, selections, states, [1], (500, 1000))
    C.prefix(*args)
    np.savez(tmp_path/"Single"/"test_500.npz", z=np.arange(4))
    with pytest.raises(AssertionError):
        C.prefix(*args)


def summary(joint, miss=None):
    saves = C.schedule([715])
    chosen = np.repeat([0, 1, 2, 0], [192, 480, 480, 480]).astype(np.uint8)
    rows = {}
    for t in saves:
        p = dict(joint=joint if t>=24000 else 0, A=90, D=82, Discs=45, poison=50)
        row = dict(auto=p, passed=t>=24000 and t!=miss, key_passed=False, forced=[dict(D=81)])
        rows[str(t)] = row
    return C.summarize(rows, chosen, saves, [715])


def test_worst_joint_and_every_reading_from_24k_are_primary():
    arms = dict(Single=summary(60), Seven=summary(65))
    report = C.decision(arms, [715], "Ten")
    assert report["advance"] and report["both"] and report["gain"] == 5
    assert report["updates"] == 755616 and report["extra_probes"] == report["skipped"] == 9792
    arms["Seven"] = summary(64.99)
    assert not C.decision(arms, [715], "Ten")["advance"]
    arms["Seven"] = summary(65, 358000)
    report = C.decision(arms, [715], "Ten")
    assert report["material"] and not report["advance"] and not report["both"]
    assert arms["Seven"]["failed"] == [358000]
