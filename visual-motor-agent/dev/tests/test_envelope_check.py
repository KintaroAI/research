"""Task 00315. Audit strict prefix bounds, time alignment and qualification rules."""
from zipfile import ZipFile

import numpy as np
import pytest
import torch

import envelope_check as E


def test_prefix_excludes_continuation_and_rejects_truncation(tmp_path):
    path = tmp_path/"training.npz"
    rows = np.arange(12, dtype=np.float32).reshape(6, 2)
    np.savez_compressed(path, losses=rows)
    with ZipFile(path) as f:
        np.testing.assert_array_equal(E.prefix(f, "losses", 5, np.float32, (2,)), rows[:5], strict=True)
        with pytest.raises(ValueError):
            E.prefix(f, "losses", 7, np.float32, (2,))
        with pytest.raises(ValueError):
            E.prefix(f, "losses", 6, np.float64, (2,))


def test_nearest_rank_uses_sum_not_separate_component_peaks():
    x = np.zeros((90048, 2), np.float32)
    x[:, 0] = np.arange(90048)
    x[0, 1] = 90049
    np.random.default_rng(77).shuffle(x)
    # Order statistics are 1..90047 and 90049. ceil(.999*90048) is 89958.
    assert E.thresholds(x) == dict(Maximum=90049., Quantile=89958., Absolute=.125)
    with pytest.raises(ValueError):
        E.thresholds(x[:-1])


def test_probe_threshold_is_strict_and_ignores_repeat():
    loss = np.array([[[.0625, .0625], [0., 0.]], [[.06, .07], [1., 1.]]], np.float32)
    np.testing.assert_array_equal(E.flags(loss, .125), [False, True])


def test_motion_observe_first_across_unreset_episode_boundary(monkeypatch):
    class FakeWorld:
        tick = 0

        def observe(self):
            return {"image": np.full((1, 64, 64, 1), self.tick % 256, np.uint8)}

        def step(self, action):
            np.testing.assert_array_equal(action, np.zeros((1, 3)))
            self.tick += 1
            return self.observe(), None

    world = FakeWorld()
    monkeypatch.setattr(E, "make_world", lambda *args, **kwargs: world)
    raw = E.motion(np.array([0, 6], np.uint8), 32)
    np.testing.assert_array_equal(raw[0, :, 0, 0], np.arange(32))
    np.testing.assert_array_equal(raw[1, :, 0, 0], (506+np.arange(32)) % 256)
    assert world.tick == 1000


def test_motion_and_letters_preserve_offset_and_check_orbits(monkeypatch):
    blocks = (("D", 15000, 15001), ("Discs", 0, 1), ("A", 11000, 11001))
    offsets = np.array([6, 0, 2], np.uint8)
    motion = np.full((1, 24, 64, 64), 123, np.uint8)
    monkeypatch.setattr(E, "known", set)
    movie = E.histories(offsets, motion, blocks=blocks)
    assert (movie[1] == 123).all()
    assert not np.array_equal(movie[0, 0], movie[0, 1])
    assert np.array_equal(movie[2, 0], movie[2, 4])
    assert not np.array_equal(movie[2, 4], movie[2, 5])
    with pytest.raises(ValueError):
        E.histories(offsets, motion, blocks=(blocks[0], blocks[1], blocks[0]))


@pytest.mark.parametrize("length,start", [(24, 0), (32, 0), (32, 8)])
def test_last_eight_never_used_as_predictor_inputs(monkeypatch, length, start):
    observed = length//4-2

    class Predictor:
        def ahead_block(self, z):
            np.testing.assert_array_equal(z.flatten(), np.arange(observed))
            return torch.tensor([1., 2.]).reshape(1, 2, 1, 1, 1)

    class Model:
        predictor = Predictor()

        def codes(self, x):
            return torch.arange(x.shape[1]//4).float().reshape(1, -1, 1, 1, 1)

        def paint(self, z):
            return z.squeeze(-1).repeat_interleave(4, dim=1)

    monkeypatch.setattr(E.S, "lag", lambda a: a.flatten())
    frames = torch.zeros((1, length, 1, 1), dtype=torch.uint8)
    key, loss = E.probe(Model(), frames, start)
    np.testing.assert_array_equal(key, start//4+np.arange(6))
    np.testing.assert_array_equal(loss[0, :, 0], [0., 2.5])


def test_all_passes_and_worst_fresh_order_required_for_primary():
    rows = [[[dict(correct=1630, passed=True) for _ in E.METHODS] for _ in range(6)] for _ in range(3)]
    rows[0][0][0]["correct"] = 1628
    assert E.decision(rows)["advance"]
    rows[2][5][0]["correct"] = 1629
    result = E.decision(rows)
    assert not result["advance"] and result["passes"]["Maximum"] == 18
    assert result["qualified"]["Quantile"]
    rows[2][5][0]["correct"] = 1632
    rows[1][4][0]["passed"] = False
    assert not E.decision(rows)["advance"]
