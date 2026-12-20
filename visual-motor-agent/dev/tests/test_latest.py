"""Online schedule, checkpoint and intervention invariants for task 00227."""
import hashlib

import numpy as np
import pytest
import torch

import latest_eval as A
import latest_model as L


@pytest.mark.parametrize("seed", (1, 2))
def test_original_tape_and_continuation(seed):
    h = hashlib.sha256()
    for i in range(120):
        h.update(L.episode(seed, i))
    assert h.hexdigest() == L.C.T.digest(L.W.train(seed))
    for i in (120, 121, 958, 959):
        xy, depth = L.W._episode(seed, i, False)
        after = L.episode(seed, i)
        np.testing.assert_array_equal(after, L.W._paint(xy, depth, 1+i%2))
        assert not np.array_equal(after, L.episode(seed, i-120))
    with pytest.raises(ValueError):
        L.episode(seed, L.EPISODES)
    with pytest.raises(ValueError):
        L.episode(0, 0)


def test_no_sampling_and_matching_budgets():
    assert L.UPDATES == 450240 == 8*120*469
    assert L.STEPS[4:10] == tuple(range(35000, 60001, 5000))
    assert L.STEPS[-6:] == tuple(range(455000, 480001, 5000))
    prefix = np.concatenate([i*500+np.arange(L.VALID) for i in range(120)])
    np.testing.assert_array_equal(prefix, L.M.T.replay(1)[:, 0])


def test_single_window_only(monkeypatch):
    # Exercise the exact step guard and the parent copy on CPU, without a CUDA graph.
    trainer = L.LatestTrainer.__new__(L.LatestTrainer)
    trainer.batch = torch.empty(1, 32, 64, 64, dtype=torch.uint8)
    trainer.base = trainer.bank = trainer.opt = None
    trainer.graph, trainer.count = False, 0
    monkeypatch.setattr(L.M, "update", lambda base, bank, opt, batch: batch.clone())
    episode = torch.from_numpy(L.episode(1, 40))
    for n in (0, 1, 468):
        window = episode[None, n:n+32]
        torch.testing.assert_close(trainer.step(window), window)
    for wrong in (window.expand(8, -1, -1, -1), window[:, :31], window.float()):
        with pytest.raises(ValueError):
            trainer.step(wrong)
    assert trainer.count == 3


def test_save_binds_training_schedule_and_base(tmp_path):
    model = L.M.build(1)
    record = dict(arm="Latest", seed=1, tick=60000, updates=56280, base_sha256="abc",
                  state=model.state_dict())
    L.C.save(tmp_path / "60000.pt", record)
    bank = A.load(tmp_path, 1, 60000, "abc", "cpu")
    assert not bank.training
    for a, b in zip(model.parameters(), bank.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError):
        A.load(tmp_path, 1, 60000, "different", "cpu")
    for key, value in (("arm", "Correct"), ("seed", 2), ("tick", 20000), ("updates", 60000)):
        L.C.save(tmp_path / "60000.pt", {**record, key: value})
        with pytest.raises(ValueError):
            A.load(tmp_path, 1, 60000, "abc", "cpu")


def test_route_axes_preserve_clip_and_draw():
    routes = [dict(ids=np.full((3, 4, 16, 2), i, dtype=np.uint8),
                   gains=np.full((3, 4, 16, 2), i/12, dtype=np.float32),
                   source=np.stack([np.full((3, 4, 16), 20*d+i, dtype=np.uint8) for d in range(4)]))
              for i in range(12)]
    grouped = A.combine(routes)
    assert grouped["ids"].shape == grouped["gains"].shape == (4, 3, 3, 4, 16, 2)
    assert grouped["source"].shape == (4, 4, 3, 3, 4, 16)
    for i, r in enumerate(routes):
        a, b = divmod(i, 3)
        np.testing.assert_array_equal(grouped["ids"][a, b], r["ids"])
        np.testing.assert_array_equal(grouped["source"][:, a, b], r["source"])


def test_exact_image_reproduction(tmp_path):
    movie = np.zeros((2, 32, 64, 64), np.uint8)
    A.movie(tmp_path / "movie.npy", movie, False)
    A.movie(tmp_path / "movie.npy", movie, True)
    movie[1, 31, 22, 12] = 1
    with pytest.raises(AssertionError):
        A.movie(tmp_path / "movie.npy", movie, True)
