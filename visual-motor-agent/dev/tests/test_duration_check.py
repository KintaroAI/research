"""Synthetic CPU checks of the independently reconstructed duration measurements."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import duration_check as D
import duration_train
import printed_train


def test_draws_extend_same_legal_starts():
    actual = D.draws()
    np.testing.assert_array_equal(actual, duration_train.draws(), strict=True)
    assert actual.shape == (80000, 3, 16)
    assert np.all(actual//500 == (actual+3)//500)
    assert not np.array_equal(actual[:40000], actual[40000:])


def test_next_loss_uses_temporal_contrast_and_equal_worlds():
    clips = np.random.default_rng(8).integers(256, size=(3, 16, 4, 64, 64), dtype=np.uint8)
    clips[0] = 0
    clips[1, :, :, :32] = 255
    net = SimpleNamespace(eye=torch.nn.Identity(), hand=lambda x: x*.25)
    x = torch.from_numpy(clips.reshape(48, 4, 64, 64)).double()/255
    actual = printed_train.objective(net.hand(x), x).numpy()
    np.testing.assert_allclose(actual, D.next_loss(net, clips), rtol=1.e-7)


def test_private_optimizer_clock_and_moments():
    p = torch.ones(3)
    group = dict(params=[0], lr=.0001, weight_decay=0., betas=(.9, .999), eps=1.e-8)
    row = dict(step=torch.tensor(80000.), exp_avg=p, exp_avg_sq=p.clone())
    state = dict(param_groups=[group], state={0: row})
    D.optimizer(state, [p])
    row["step"] -= 1
    with pytest.raises(ValueError):
        D.optimizer(state, [p])
    row["step"] += 1
    row["exp_avg_sq"][1] = -1
    with pytest.raises(ValueError):
        D.optimizer(state, [p])


def test_four_observations_cross_wrap_and_predict_sixteen_more_steps():
    # Two equal discs exchange detector order between frame zero and three.
    start = np.array([[32.5, 38.5], [62.5, 9.5]])
    velocity = np.array([[-1., 0.], [1., 0.]])
    path = (start+np.arange(20)[None, :, None, None]*velocity) % 64
    dist = np.abs(D.GRID-path[:, :4, :, None, None, :])
    disc = (np.minimum(dist, 64-dist)**2).sum(-1) <= 9.5**2
    clips = np.where(disc.any(2), 94, 21).astype(np.uint8)
    estimate = D.tracks(clips)
    move, future = D.track_errors(estimate, path)
    np.testing.assert_allclose(move, 0, atol=1.e-9)
    np.testing.assert_allclose(future, 0, atol=1.e-9)
    assert D.straight(path).all()
    path[:, -1, 0, 0] += 4
    np.testing.assert_array_equal(D.straight(path), [[False, True]])
    move, future = D.track_errors(estimate, path)
    np.testing.assert_allclose(move, 0, atol=1.e-9)
    np.testing.assert_allclose(future, [[4, 0]], atol=1.e-9)
    path[:, 1, 1, 1] += .2
    assert not D.straight(path).any()  # also check increments inside the observed clip


def test_text_age_and_changed_edges_are_different_partitions():
    truth = np.full((1, 4, 64, 64), D.W.BACKGROUND, np.uint8)
    decoded = truth.copy()
    truth[0, :, 1, 1] = D.W.INK
    truth[0, -1, 1, 49] = D.W.INK
    row = D.subsets([D.groups(truth, decoded)], D.W.edges(truth, decoded))
    assert row["all"]["pairs"] == 20
    assert row["new"]["pairs"] == 8 and row["old"]["pairs"] == 12
    assert row["age_3"]["pairs"] == 4 and row["age_4"]["edge_rmse"] is None
    assert row["steady"]["pairs"] == 16 and row["changed"]["pairs"] == 4
    assert row["new"]["changed_pairs"] == 4 and row["old"]["changed_pairs"] == 0
    assert row["new"]["contrast_pct"] == 0


def test_disc_edges_group_checker_body_and_mixed_dot_pairs():
    def four(rows):
        return np.tile(np.uint8(rows), (1, 4, 2, 1))
    truth = four([21, 94, 21, 94, 21, 161, 94, 94])
    material = four([0, 1, 0, 2, 0, 3, 1, 1])
    body = four([0, 1, 3, 3, 0, 0, 2, 2])
    counts = D.groups(truth, 255-truth, material, body)
    row = D.subsets([counts], D.W.edges(truth, 255-truth))
    assert row["all"]["pairs"] == 48
    for kind in ("food", "checker", "dot"):
        assert row[kind]["pairs"] == row[kind+"_steady"]["pairs"] == 16
        assert row[kind]["contrast_pct"] == -100
        assert row[kind+"_changed"]["pairs"] == 0
    for kind in ("checker_interior", "checker_rim", "dot_plain", "dot_mixed"):
        assert row[kind]["pairs"] == 8


def test_unmatched_centers_do_not_count_towards_jitter():
    offsets = np.zeros((2, 4, 2))
    offsets[0, 1:3, 0] = 2
    offsets[1, 2] = np.nan
    offsets[1, 3, 1] = -4
    counts = D.offset_counts([offsets])
    assert counts["offsets_per_frame"][2] == dict(n=2, exact=0, within2=1, missing=1)
    assert counts["adjacent"] == dict(paired=4, changed_offset=2)


def test_decision_is_based_on_endpoints_only():
    def make(error, contrast, passed, median, hits):
        row = dict(n=2048, median=median, within_two=hits)
        return dict(mean_edge_rmse=error, passed=passed, split=dict(discs=dict(food=dict(contrast_pct=contrast))),
                    motion=dict(total=dict(reconstructed=row)), projection=dict(reconstructed=dict(all=row, straight=row)))
    rows = {"40000": make(20, 60, True, .7, 1980), "60000": make(10, 75, True, .1, 2010),
            "80000": make(19, 65, True, .6, 1970)}
    target = D.decision(rows)
    assert target["visibly_promising"] and target["food_gain_at_least_5pp"]
    assert target["motion"]["displacement"]["median_improved"]
    assert target["motion"]["projection_straight"]["within_two_change"] == -10
    assert not target["motion"]["projection_all"]["within_two_improved"]
    rows["80000"]["passed"] = False
    assert not D.decision(rows)["visibly_promising"]
    rows["80000"] = make(19.001, 64.999, True, .6, 1970)
    assert not D.decision(rows)["visibly_promising"]
    assert not D.decision(rows)["food_gain_at_least_5pp"]
