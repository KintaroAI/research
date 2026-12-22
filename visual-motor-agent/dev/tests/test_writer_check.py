"""Task 00306. Synthetic cases for the independent audit."""
import numpy as np
import pytest

import writer_check as W


def test_keep_previous_but_allow_allocation_and_update_actual_sum():
    near = np.array([.72, .69, 0.])
    near /= np.linalg.norm(near)
    keys = np.array([[1., 0., 0.], [0., 1., 0.], near, [0., 0., 1.]])
    saves = (0, 1000, 1500, 2000)
    normal, _, _ = W.replay(keys, "Spread", saves)
    chosen, sums, counts = W.replay(keys, "Guard", saves)
    np.testing.assert_array_equal(normal, [0, 1, 0, 2])
    np.testing.assert_array_equal(chosen, [0, 1, 1, 2])
    np.testing.assert_array_equal(sums[2, 1], near+keys[1])
    np.testing.assert_array_equal(counts[-1], [1, 2, 1])
    # Starting with no state, then with an empty slot and no previous-writer bias.
    read = W.deploy(keys, sums[:2], counts[:2])
    np.testing.assert_array_equal(read, [[0, 0, 0, 0], [0, 1, 0, 2]])


def test_margin_inclusive_and_open_threshold_adapts():
    for x, expected in ((.05, 1), (.0501, 0)):
        key = np.array([x, 0., -np.sqrt(1-x*x)])
        assert W.writer(key, np.eye(3), np.ones(3, int), 1, True) == expected
    sizes = np.array([[7, 0, 0], [8, 0, 0]])
    sums = np.zeros((2, 3, 2))
    sums[:, 0, 0] = sizes[:, 0]
    np.testing.assert_array_equal(W.deploy(np.array([[.6, .8]]), sums, sizes), [[0], [1]])


def test_prefix_requires_every_common_forecast_and_loss(tmp_path):
    logs = {}
    for name, slot in (("Spread", 0), ("Guard", 2)):
        folder = tmp_path/name
        folder.mkdir()
        np.savez(folder/"349500.npz", weights=np.ones(3), moments=np.ones(3))
        np.savez(folder/"test_349500.npz", pixels=np.ones(2))
        logs[name] = (np.r_[np.zeros(699), slot], None, np.r_[np.zeros(699), slot])
    assert W.prefix(tmp_path, logs, (W.BEFORE, W.AFTER)) == [699]
    logs["Spread"][2][698] = 1
    with pytest.raises(AssertionError):
        W.prefix(tmp_path, logs, (W.BEFORE,))
    logs["Spread"][2][698] = 0
    np.savez(tmp_path/"Spread"/"test_349500.npz", pixels=np.zeros(2))
    with pytest.raises(AssertionError):
        W.prefix(tmp_path, logs, (W.BEFORE,))


def test_writer_match_requires_both_d_visits_in_slot_zero():
    chosen = np.repeat([0, 1, 2, 0], [192, 480, 480, 480])
    chosen[699] = 0
    visits, summary = W.writer_stats(chosen)
    assert summary == dict(mapping=[2, 0, 1], correct=1631, longest=1, D_slot=0)
    assert visits[2] == dict(start=336000, end=576000, episodes=[1, 0, 479], switches=2)
    chosen[-1] = 1
    with pytest.raises(ValueError):
        W.writer_stats(chosen)


def test_independent_motion_routes_and_recordings():
    data = [{k: np.tile([2, i, 2-i], (1024, 1)) for k in ("food", "poison")} for i in range(3)]
    routes = np.repeat([0, 1, 2, 1], 256)
    row = {}
    for kind in ("food", "poison"):
        records = {str(s): dict(n=512, hits=i*256, misses=512-i*256, held=i/2, lost=1-i/2)
                   for s, i in zip(W.cross_discs.OPEN, [0, 1, 2, 1], strict=True)}
        row[kind] = dict(n=2048, hits=1024, misses=1024, held=.5, lost=.5, recordings=records)
    W.motion(data, routes, row)
    with pytest.raises(ValueError):
        W.motion(data, routes[::-1], row)


def test_decisions_use_forced_d_and_every_reading_from_24k():
    chosen = np.repeat([0, 1, 2, 0], [192, 480, 480, 480])
    assert len(W.SAVES) == 43 and W.BEFORE in W.SAVES and W.AFTER in W.SAVES
    def arm(joint, d, missed):
        rows = {str(t): dict(auto=dict(joint=joint, D=95), passed=t >= 24000 and t != missed,
                             forced=[dict(D=d if W.AFTER <= t <= 576000 else 80)])
                for t in W.SAVES}
        return W.summarize(rows, chosen)
    arms = dict(Spread=arm(60, 50, None), Guard=arm(70, 80, None))
    score = W.result(arms, [699])
    assert score["advance"] and score["destructive"]
    assert not W.result(arms, [699, 700])["destructive"]
    arms["Guard"] = arm(70, 80, W.AFTER)
    assert arms["Guard"]["all_ends"] and not W.result(arms, [699])["advance"]
    arms["Spread"] = arm(60, 50.01, None)
    assert not W.result(arms, [699])["destructive"]
