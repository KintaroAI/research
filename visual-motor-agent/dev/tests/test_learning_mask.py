import numpy as np
import pytest
import torch

import learning_mask as M


@pytest.mark.parametrize("seed", (1, 2))
def test_continuous_tape_and_per_row_labels(monkeypatch, seed):
    monkeypatch.setattr(M, "BLOCK", 40)
    src = [np.broadcast_to((np.arange(80)+100*i).astype(np.uint8)[:, None, None], (80, 64, 64))
           for i in (0, 1)]
    x = M.interleave(src, seed, 160)
    draws = M.schedule(seed, 160)
    np.testing.assert_array_equal(draws[:, 0], np.arange(129))
    assert np.all((0 <= draws) & (draws <= draws[:, :1]))
    label = M.labels(seed, draws)
    np.testing.assert_array_equal(label, x[draws + 31, 0, 0] // 100)
    for i in (0, 1):
        np.testing.assert_array_equal(x[x[:, 0, 0] // 100 == i], src[i])
    # No warmup at the second visit. Recover a full 31 mixed windows.
    a = x[np.arange(9, 41)[:, None] + np.arange(32), 0, 0] // 100
    np.testing.assert_array_equal((a == 2-seed).sum(axis=1), np.arange(1, 33))
    assert np.any(label[:, 0, None] != label[:, 1:])


def test_per_example_steps_and_loser_stays_frozen(monkeypatch):
    class Toy(torch.nn.Module):
        cfg = {"lr": .01}

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.arange(1., 5.))

        def dream(self, context, steps):
            assert context.shape == (8, 24, 64, 64)
            return torch.full_like(context[:, :steps], 0 if self.w[0] else 255)

    calls = []
    def update(model, opts, batch):
        calls.append(batch[:, 0, 0, 0].tolist())
        model.w.grad = torch.ones_like(model.w)
        opts[0].step()

    monkeypatch.setattr(M.C, "update", update)
    tr = M.Trainer(Toy(), np.array([True, False, True, False]), graph=False)
    x = torch.arange(8, dtype=torch.uint8)[:, None, None, None].expand(-1, 32, 64, 64).clone()
    x[:, 24:] = 0
    x[1::2, 24:] = 255
    x[0, 24:28] = 255
    choice, err = tr.assign(x)
    assert err[0, 0] == err[0, 1] == 4 * 4096 * 255**2
    assert choice.tolist() == [0, 1]*4
    tr.learn(x, choice.numpy())
    assert calls == [[0, 2, 4, 6], [1, 3, 5, 7]]
    before = tr.signature(1)
    tr.learn(x, np.zeros(8, dtype=np.int8))
    assert tr.signature(1) == before
    assert [h.clock for h in tr.halves] == [2, 1]
    with pytest.raises(ValueError):
        tr.learn(x, np.full(8, -1, np.int8))
