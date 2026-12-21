"""Task 00232. The training clock runs in observation time across episode boundaries."""
import numpy as np
import pytest
import torch
from torch import nn

import clock_bank as C


@pytest.mark.parametrize("seed", [1, 2])
def test_global_clock_uses_last_observation_and_preserves_prefix(seed):
    # Only full 24 + 8 windows train. The external clock advances over the skipped ticks too.
    starts = (500*np.arange(960)[:, None] + np.arange(469)).ravel()
    options = np.column_stack(np.triu_indices(20, 1)).astype(np.uint8)
    rng = np.random.default_rng([232, seed, 0, 0])
    pairs = options[rng.integers(190, size=30000)]
    expected = np.repeat(pairs, 16, axis=0)[starts+23]
    for end, size in ((60000, 56280), (480000, 450240)):
        x, ids = C.schedule(seed, end)
        np.testing.assert_array_equal(x, starts[:size], strict=True)
        np.testing.assert_array_equal(ids, expected[:size], strict=True)


def test_clock_pair_is_independent_of_history_and_always_mixed_equally():
    gate = C.Clock()
    assert not list(gate.parameters())
    for pair in ([4, 19], [0, 5], [4, 19]):
        gate.pair.copy_(torch.tensor(pair))
        scores = gate(torch.stack((torch.zeros(6), torch.ones(6))))
        values, ids = scores.topk(2)
        assert ids.sort().values.tolist() == [pair, pair]
        assert (values.softmax(-1) == .5).all()
    for bad in ((3, 0, 0), (1, 2001, 0), (1, 1001, 4)):
        with pytest.raises(ValueError, match="Unknown clock"):
            C.pairs(1, *bad)
    with pytest.raises(ValueError, match="budget"):
        C.schedule(1, 60001)


@pytest.mark.parametrize("tick", [20000, 480000])
def test_checkpoint_checks_private_counts_even_if_total_is_correct(tmp_path, monkeypatch, tick):
    template = nn.Linear(2, 1).requires_grad_(False)
    monkeypatch.setattr(C.M, "initial", lambda *_: (None, template, None, "dense"))
    updates = tick//500*469
    _, ids = C.schedule(1, 480000)
    steps = torch.from_numpy(np.bincount(ids[:updates].ravel(), minlength=20))
    weights = torch.arange(60, dtype=torch.float32).reshape(20, 3)
    data = dict(arm="Clock", seed=1, base_sha256="dense", period=16, updates=updates,
                tick=tick, steps=steps, weights=weights)
    path = tmp_path / f"{tick}.pt"
    torch.save(data, path)
    _, nets, sentinel = C.load(tmp_path, tmp_path, 1, tick, "cpu")
    assert isinstance(sentinel, nn.Identity) and len(nets) == 20
    for net, row in zip(nets, weights):
        assert not net.training and torch.equal(C.M.flat(net.parameters()), row)
    torch.save(dict(data, period=8), path)
    with pytest.raises(ValueError, match="checkpoint"):
        C.load(tmp_path, tmp_path, 1, tick, "cpu")
    steps[0] += 1
    steps[1] -= 1
    torch.save(data, path)
    with pytest.raises(AssertionError):
        C.load(tmp_path, tmp_path, 1, tick, "cpu")
