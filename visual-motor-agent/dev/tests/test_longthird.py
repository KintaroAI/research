"""Task 00417. Tests for alignment, held-out access, switching and acquisition."""
import numpy as np
import pytest

import longthird as train
import longthird_inputs as inputs
import longthird_scores as score


def test_archive_authentication_rejects_unrelated_experiment(tmp_path):
    (tmp_path/"SHA256RESULT").write_text("0"*64+"  stream/frames.npy\n")
    with pytest.raises(ValueError, match="vm-00401"):
        inputs.verify_previous(tmp_path)


def test_preserve_prefix_and_expose_final_partial_cycle():
    ticks = np.arange(40, 999993, 16)
    choices = train.sample(ticks)
    prev = ticks[ticks < 60000]
    np.testing.assert_array_equal(choices[ticks[choices] < 60000], train.prior.sample(prev))
    assert np.all(np.diff(choices) > 0)
    assert np.isin(np.flatnonzero(ticks >= 978000), choices).all()
    assert train.SAVES[:14] == train.prior.SAVES
    assert tuple(sorted(set(train.SAVES))) == train.SAVES
    assert set(train.FULL) <= set(train.SAVES)
    assert train.SAVES[-12:] == tuple(range(978000, 1000001, 2000))
    assert train.ORDER == ("Discs", "A", "Breakout")
    assert train.ORDER[(train.SAVES[-1]-1)//2000 % 3] == "A"
    # The letter diagnostic needs at least one complete window per A visit.
    t = ticks[choices]
    usable = ((t-1)//2000 % 3 == 1) & ((t-24)//500 == (t+7)//500)
    np.testing.assert_array_equal(np.unique((t[usable]-1)//6000), np.arange(167))


def scripted():
    # New wins at 4k and exits at 6k. A last-tick admission cannot train.
    times = np.arange(48, 1000001, 16)
    after = np.tile(np.array([0, 1], np.uint8), (len(times), 1))
    after[((times >= 4000) & (times < 6000)) | (times == 1000000), 1] = 2
    before = np.vstack([np.array([0, 1], np.uint8), after[:-1]])
    ids = np.column_stack([before, 3-before.sum(axis=1)]).astype(np.uint8)
    errors = np.tile([0., 1., 2.], (len(times), 1))
    errors[before[:, 1] != after[:, 1]] = [0., 2., 1.]
    writes = np.tile(np.array([0, 1], np.uint8), (999969, 1))
    writes[4001-32:6001-32, 1] = 2
    return dict(ids=ids, errors=errors, after=after, writes=writes, origin=times-8)


def test_last_admission_and_first_mixed_windows_are_separate():
    log = scripted()
    r = score.allocation(log, np.array([0, 1]))
    assert r["all"]["counts"] == [999969, 997969, 2000]
    assert r["all"]["admissions"] == [0, 1, 2]
    assert r["switches"] == 2 and r["inside"] == 0 and r["last_admission"]
    assert r["pairs"] == {"P1+P2": 997969, "P1+New": 2000, "P2+New": 0}
    assert r["intervals"] == [(4001, 6000)]
    assert r["mixed"]["ticks"] == 499*31
    assert r["board_change"]["ticks"] == 167*3*31
    assert r["continuous_A"]["ticks"] == 167*4*469
    assert [r["worlds"][w]["pure"]["ticks"] for w in train.ORDER] == [167*1969]*2+[166*1969]
    b = r["worlds"]["Breakout"]
    assert b["all"]["first_update"] == 4001
    assert b["pure"]["first_update"] == 4032
    assert b["pure"]["counts"][2] == 1969
    assert b["late"]["ticks"] == 5907 and b["late"]["counts"][2] == 0
    assert b["residence"]["longest"] == [1969, 1969, 1969]
    assert b["residence"]["switches"] == 0
    assert b["residence"]["pairs"]["P1+New"] == 1969
    assert len(r["visits"]) == 500 and r["visits"][-1]["world"] == "A"
    assert len(r["cycles"]) == 167 and r["cycles"][-1]["ticks"] == 4000
    log["writes"][-1, 1] = 2
    with pytest.raises(ValueError, match="assignments"):
        score.allocation(log, np.array([0, 1]))


def test_world_stretches_cut_at_mixed_windows_and_visits():
    inactive = np.full(4*2000-31, 2)
    inactive[1000:1969] = 1
    inactive[3969:4004] = 0  # 31 mixed, then 4 pure Breakout.
    data = score.residence(inactive)
    assert data["Discs"]["longest"] == [1969, 1969, 969]
    assert data["Discs"]["switches"] == 1
    assert data["Breakout"]["pairs"]["P2+New"] == 4
    assert data["Breakout"]["switches"] == 1
    assert data["A"]["longest"] == [1969, 1969, 0]


def test_copy_floor_strict_lead_and_half_occupancy_are_independent():
    def result(*hits):
        return dict(forced=[dict(counts=dict(ball=dict(hits=h))) for h in hits])
    tests = {4000: dict(**result(50, 1, 1), Copy=dict(counts=dict(ball=dict(n=1005, hits=6)))),
             990000: result(150, 107, 150), 996000: result(151, 106, 152),
             998000: result(0, 0, 0), 1000000: result(0, 0, 0)}
    late = dict(ticks=5907, counts=[5907, 2954, 2953])
    training = dict(worlds=dict(Breakout=dict(late=late)))
    decision = score.verdict(tests, training)
    assert decision["skills"]["P1"]["passed"] == [False, True]
    assert decision["skills"]["P2"]["passed"] == [True, False]
    assert decision["skills"]["New"]["acquired"]
    assert not decision["skills"]["New"]["best"]
    assert not decision["sustained"]
    late["counts"] = [5907, 2953, 2954]
    assert score.verdict(tests, training)["sustained"]
