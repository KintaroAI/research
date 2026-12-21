"""Task 00238. One challenger, three private AdamW slots, identical initial tie rules."""
import itertools

import numpy as np
import pytest
import torch

import challenge_bank as B
import pages_train as T


def test_only_outsider_and_swaps():
    assert B.selection(np.ones(4)) == [0, 1, 3]
    p = B.Policy(1, 4)
    for ids in itertools.permutations(range(4)):
        for error, slot in ((0, 0), (1, -1), (2, -1), (3, -1), (4, 2)):
            outsider = p.outsider(ids[:3])
            assert outsider == ids[3]
            after, swapped = p.verdict(ids, [1, 2, 3, error])
            assert swapped == slot
            assert p.outsider(after) == ids[slot]
    with pytest.raises(ValueError):
        B.Policy(1, 3)


def test_same_initial_four(monkeypatch):
    monkeypatch.setattr(T, "visual_interface", lambda _, size, device: (T.vision_model.vision(device), "test"))
    for seed in (1, 2):
        _, _, bank, _, hashes = T.create(None, seed, "cpu", size=4)
        assert bank.rows.shape == (4, 3, 2699200)
        assert not torch.count_nonzero(bank.rows[:, 1:]) and not torch.count_nonzero(bank.steps)
        assert hashes == T.create(None, seed, "cpu", size=20)[-1][:4]
