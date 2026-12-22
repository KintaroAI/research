"""CPU checks of first-occurrence grouping and causal retrieval."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import stream_bank as B


def history(*clips):
    return np.broadcast_to(np.repeat(np.asarray(clips, np.uint8), 4)[:, None, None],
                           (4*len(clips), 64, 64)).copy()


def codes(x):
    return x.float().reshape(1, -1, 4, 64, 64).mean((2, 3, 4))[:, :, None, None, None].expand(
        -1, -1, 64, 4, 4)


def remember(z, length, off):
    assert z.shape == (1, 1, 16, 64) and length.tolist() == [1] and off
    return z[:, 0, :, :32], None


def test_ignore_all_but_first_history_with_a_given_opening(monkeypatch):
    first, duplicate, other = history(6, 1, 3), history(6, 88, 99), history(7, 7)
    # A distinct pixel pattern has the same code as the first opening.
    diff = history(6, 4, 8)
    diff[:2], diff[2:4] = 5, 7
    examples = [(x, {"position": i}) for i, x in enumerate((first, other, duplicate, diff))]
    monkeypatch.setattr(B.start_bank, "histories", lambda: iter(examples))
    bank = B.entries(SimpleNamespace(ticks=torch.arange(25), remember=remember),
                     SimpleNamespace(codes=codes))
    assert bank["sources"] == [{"position": i} for i in (0, 1, 3)]
    assert len(set(bank["opening_sha256"])) == 3
    assert bank["states"].shape == (3, 16, 32)
    assert bank["states"][:, 0, 0].tolist() == [6., 7., 6.]
    assert bank["signatures"][:, 0].tolist() == [2., 7., 6.]


def stream():
    # NaNs on padding, markers, other rows and targets detect accidental access.
    lengths = torch.tensor([6, 4, 2, 3, 6, 5, 3, 2, 4, 5, 6, 3])
    z = torch.full((12, 6, 16, 64), torch.nan)
    for i, x in [(2, 1), (3, 2), (4, 3), (5, 6), (7, 4), (8, 5), (9, 7), (10, 8)]:
        z[i, 7-int(lengths[i]):] = x
    return dict(z=z, length=lengths, target=torch.full((12,), torch.nan))


def test_queries_use_exactly_four_histories_ending_at_trigger():
    bank = dict(signatures=torch.tensor([[2.], [4.], [6.]], dtype=torch.float64).expand(-1, 64))
    keys = [dict(slot=0, at=6), dict(slot=3, at=11)]
    result = B.retrieve(bank, keys, stream())
    assert result["queries"][0].tolist() == [3.]*64
    assert result["queries"][3].tolist() == [6.]*64
    assert result["distances"][0].tolist() == [1., 1., 3.]
    assert result["distances"][3].tolist() == [4., 2., 0.]
    assert result["choices"] == {0: 0, 3: 2}
    # The two slots may also choose the same representative independently.
    bank["signatures"] = bank["signatures"][:1]
    assert B.retrieve(bank, keys, stream())["choices"] == {0: 0, 3: 0}


def test_no_lookahead_or_repeated_allocation():
    bank = dict(signatures=torch.zeros(2, 64))
    keys = [dict(slot=3, at=6)]
    for bad in (3, 13):
        with pytest.raises(ValueError, match="Invalid recruitment"):
            B.retrieve(bank, [dict(slot=0, at=bad)], stream())
    with pytest.raises(ValueError, match="Invalid recruitment"):
        B.retrieve(bank, keys+keys, stream())
    with pytest.raises(ValueError, match="Invalid context"):
        B.retrieve(bank, [dict(slot=3, at=7)], stream())


def test_bank_membership_uses_original_shuffle():
    bank = B.entries(SimpleNamespace(ticks=torch.arange(25), remember=remember),
                     SimpleNamespace(codes=codes))
    assert len(bank["states"]) == len(bank["signatures"]) == len(bank["sources"]) == 89
    assert [s["position"] for s in bank["sources"] if s["kind"] == "R"] == [2]
    assert [s["index"] for s in bank["sources"][:3]] == [21508, 5922, 32458]
