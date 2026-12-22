"""Task 00319. Verify continuous routing, trace alignment and skill transfer boundaries."""
import numpy as np
import pytest

import reassign_check as C


def test_patch_splices_completed_paths_without_resetting_radius():
    labels = np.repeat(np.array([0, 2], np.uint8), 50)
    scores = np.tile([.9, 0., .9], (69, 1))
    # After the change, Guard and Radius retain different slots within the allowance.
    scores[50:] = [.97, 0., .98]
    radii = np.array([.01, .10, .20])
    policies, pair, offsets = C.assign(scores, radii, labels)
    np.testing.assert_array_equal(np.flatnonzero(offsets), np.arange(19, 50))
    assert not policies[0].any() and (pair[1] == 2).all()
    assert not pair[0, 19:50].any() and (pair[0, 50:] == 2).all()
    assert C.R.routes(scores[50:], radii)[1, 0] == 0
    # Labels cannot affect Radius, including at a new pure interval.
    _, control, _ = C.assign(scores, radii, np.zeros(100, np.uint8))
    np.testing.assert_array_equal(control[1], pair[1])
    np.testing.assert_array_equal(control[0], pair[1])


def test_reassignment_counts_separate_mixed_and_pure_and_include_warmup():
    guard = np.zeros((2, C.T.N), np.uint8)
    patch = guard.copy()
    patch[1, 904:904+777] = 2
    radius = patch.copy()
    radius[0, 57:59] = 2
    offsets = np.zeros_like(guard)
    offsets[0, 57:59] = [8, 7]
    writers = dict(Guard=guard, Patch=patch, Radius=radius)
    result = C.changes(writers, offsets)
    assert result["Guard_Patch"]["common_updates"] == 3873
    assert result["Guard_Patch"]["first_difference_tick"] == 3936
    assert result["Patch_Radius"]["first_difference_tick"] == 89
    assert result["Patch_Radius"]["by_onset"][6:8] == [1, 1]
    assert result["Guard_Radius"]["by_slot"][0][2] == 779
    assert result["Guard_Radius"]["by_film"] == [2, 777]
    radius[-1, 909] = 0
    with pytest.raises(ValueError):
        C.changes(writers, offsets)
    radius[-1, 909] = 3
    with pytest.raises(ValueError):
        C.changes(writers, offsets)


def test_common_prefix_includes_shared_checkpoint_forecasts(tmp_path, monkeypatch):
    monkeypatch.setattr(C.T, "SAVES", (0, 500))
    folders, states, costs = {}, {}, {}
    for arm in C.ARMS:
        root = folders[arm] = tmp_path/arm
        root.mkdir()
        shifted = int(arm == "Radius")
        states[arm] = {0: (np.zeros(2),), 500: (np.full(2, shifted),)}
        costs[arm] = np.zeros((1, 5, 2))
        if shifted:
            costs[arm][:, 1:] += 1
        np.savez(root/"test_0.npz", x=np.zeros(2))
        np.savez(root/"test_500.npz", x=np.full(2, shifted))
    differences = dict(Guard_Patch=dict(common_updates=4, first_difference_tick=501),
                       Guard_Radius=dict(common_updates=1, first_difference_tick=33),
                       Patch_Radius=dict(common_updates=1, first_difference_tick=33))
    C.prefixes(folders, costs, states, differences)
    costs["Patch"][0, 2] = 1
    with pytest.raises(AssertionError):
        C.prefixes(folders, costs, states, differences)
    costs["Patch"][0, 2] = 0
    np.savez(folders["Guard"]/"test_500.npz", x=np.ones(2, int))
    with pytest.raises(AssertionError):
        C.prefixes(folders, costs, states, differences)


def test_replay_compares_pure_split_on_exact_target_and_both_openings(monkeypatch):
    def replay(codec, net, base, ids, state, frames, writers, losses, split, lr):
        assert len(writers) == len(losses) == len(frames)-31
        assert state == (int(frames[0]),)
        calls.append((int(frames[0]), int(frames[-1]), int(writers[-1]), split))
        return (int(frames[split]),), (int(frames[-1])+1,)

    monkeypatch.setattr(C.T, "replay", replay)
    calls = []
    movies = {0: np.arange(3000), 1: np.arange(3000, 6000)}
    states = {a: {0: (0,), 500: (500,), 3000: (3000,)} for a in C.ARMS}
    writers = {a: np.zeros((2, C.T.N), np.uint8) for a in C.ARMS}
    writers["Radius"][0, 57:] = 2
    writers["Patch"][1, 904] = 2
    losses = {a: np.zeros((2, C.T.N, 2)) for a in C.ARMS}
    counts = dict(Guard_Patch=dict(common_updates=3873), Patch_Radius=dict(common_updates=57),
                  Guard_Radius=dict(common_updates=57))
    C.replay(None, None, None, None, states, movies, writers, losses, counts, .0003)
    assert calls == [(0, 499, 0, 57), (0, 499, 2, 57), (3000, 3935, 0, 904), (3904, 3935, 2, 0)]


def arm(joint, miss=None):
    chosen = np.zeros((32, C.T.N), np.uint8)
    mixed = np.zeros_like(chosen, bool)
    rows = {}
    for t in C.T.SAVES:
        pct = dict(joint=joint if t in C.T.LAST else 80., D=79.9 if t==miss else 81.,
                   A=82., Discs=46., poison=51.)
        rows[str(t)] = dict(auto=pct, passed=t!=miss)
    return C.summarize(rows, chosen, mixed)


def test_change_order_sensitivity_regression_and_transient_failures():
    arms = dict(Guard=arm(70), Patch=arm(74), Radius=arm(72))
    report = C.decision(arms, {}, "Ten")
    assert report["advance"] and not report["harm"]
    assert report["gaps"] == {"Guard_Patch": 4, "Patch_Radius": -2, "Guard_Radius": 2}
    arms["Radius"] = arm(72, 3000)
    assert arms["Radius"]["minima"]["D"] == dict(pct=79.9, tick=3000)
    assert not C.decision(arms, {}, "Ten")["advance"]
    arms["Radius"] = arm(68)
    assert C.decision(arms, {}, "Ten")["harm"]
    arms["Radius"] = arm(68.1)
    assert C.decision(arms, {}, "Ten")["unresolved"]
