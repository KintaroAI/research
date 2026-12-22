"""Task 00321. Test causal indexing, tied choices, circular encoding and scoring."""
import numpy as np
import pytest
import torch

import unbroken_check as C


def test_ordered_letters_alternate_rule_and_speed_but_keep_page():
    b = np.arange(16, dtype=np.uint8)
    for i in range(4):
        frames, labels, pace, phase, actions = C.letters(i, b)
        assert labels[0] == (0 if i%2 else 2) and pace[0] == i//2
        assert actions[0] == labels[0] and len(actions) == 357
        boundaries = C.K.changes(labels)
        np.testing.assert_array_equal(boundaries, C.K.changes(pace))
        assert ((boundaries+phase) % 7 == 0).all()
        for a, end in zip(boundaries[:-1], boundaries[1:]):
            length = (end-a)//7
            assert (8 <= length <= 16) if pace[a] else (48 <= length <= 80)
        first = np.roll(b, 1) if actions[0] == 2 else C.cross.NEXT[b]
        np.testing.assert_array_equal(frames[7-phase], C.C.pixels(first))


def test_every_order_uses_only_own_completed_windows():
    n = 140
    for first in (0, 20, 100):
        mark = np.zeros(n, bool)
        mark[(first+np.array([-3, -2, -1, 0, 1, 2, 6])) % n] = True
        ix, flags = C.flags(mark, first)
        assert len(ix) == n-37 and ix[0] == (first+6)%n and ix[-1] == (first-32)%n
        assert not flags[:2].any() and flags[2:, 0].all() and not flags[2:, 1:].any()
        mark[(first+6)%n] = False
        assert not C.flags(mark, first)[1].any()


def test_batch_reconstruction_wraps_at_end_and_detects_corruption():
    n = 384
    frames = np.zeros((n, 64, 64), np.uint8)
    frames[:, 0, 0] = np.arange(n) % 256
    frames[:, 0, 1] = np.arange(n)//256
    table = torch.from_numpy(np.random.default_rng(321).standard_normal((n, 64, 4, 4), dtype=np.float32))

    class Predictor:
        def ahead_block(self, z):
            assert z.shape[1] == 6
            return torch.zeros_like(z[:, :2])

    class Model:
        predictor = Predictor()

        def codes(self, x):
            starts = x[:, :, 0, 0].long()+256*x[:, :, 0, 1].long()
            np.testing.assert_array_equal(starts, (np.arange(n)[:, None]+np.arange(4)) % n)
            return table[starts[:, 0], None]

        def paint(self, z):
            return torch.zeros((len(z), 8, 64, 64))

    idx = np.arange(n)[:, None]
    z = table[(idx+4*np.arange(8)) % n]
    latent = (z[:, 5:6]-z[:, 6:]).square().flatten(1).mean(1)
    target = torch.from_numpy(frames[(idx+np.arange(24, 32))%n])
    loss = torch.column_stack((latent, (target.float()/255).square().flatten(1).mean(1))).numpy()
    keys = C.verify(Model(), frames, table.numpy(), loss, 2)
    np.testing.assert_allclose(keys[-1], C.S.lag(z[-1:, :6].numpy())[0], atol=1.e-12)
    loss[-1, 1] += .2
    with pytest.raises(AssertionError):
        C.verify(Model(), frames, table.numpy(), loss, 2)


def test_pure_mapping_raw_recruitment_and_mixed_targets():
    labels = np.repeat(np.arange(3, dtype=np.uint8), 100)
    mapping = np.array([2, 0, 1])
    path = mapping[labels[37:]]
    held = {w: np.full(10, mapping[i]) for i, w in enumerate(C.WORLDS)}
    row = C.assess(labels, labels, path, held, False)
    assert row["mapping"] == [2, 0, 1] and row["first"] == [101, 201, 38]
    assert row["open"] == [10]*3 and row["passed"]
    assert row["pure"] == np.diag([63, 69, 69]).tolist()
    assert row["mixed"] == np.diag([0, 31, 31]).tolist()
    assert row["lags"] == [0, 0] and row["pace"] == [[], [0], [0]]
    fixed = C.assess(labels, labels, path, held, True)
    assert fixed["mapping"] == [0, 1, 2] and not fixed["passed"]
    assert fixed["longest"] == 69


def test_recovery_starts_at_eighth_run_opening_and_never_crosses_onset():
    labels = np.repeat([0, 1, 2], [55, 10, 7])
    hit = np.ones(len(labels)-37, bool)
    hit[55-37:57-37] = False
    assert C.recovery(labels, labels, hit) == ([2, -1], [[], [2], [-1]])
    hit[57-37] = False
    assert C.recovery(labels, labels, hit)[0] == [-1, -1]


def test_two_starts_recruit_independently_and_open_lookup_uses_raw_slots():
    labels = np.repeat(np.arange(3, dtype=np.uint8), 96)
    starts = (0, 96)
    centers = np.eye(3)
    n = len(labels)
    keys = centers[np.roll(labels, -31)]
    cases = {w: centers[[i]] for i, w in enumerate(C.WORLDS)}
    saved = dict(chosen=np.zeros((2, 4, n-37), np.uint8), flags=np.zeros((2, 4, n-37), bool),
                 sums=np.empty((2, 4, 3, 3)))
    saved.update({w: np.empty((2, 4, 1), np.uint8) for w in C.WORLDS})
    for i, offset in enumerate(starts):
        truth = np.roll(labels, -offset)[37:]
        for j in range(4):
            raw = (np.arange(3)-(i if j else 0))%3
            saved["chosen"][i, j] = raw[truth]
            saved["sums"][i, j] = centers if j == 0 else np.diag(np.bincount(truth))[np.argsort(raw)]
            for k, w in enumerate(C.WORLDS):
                saved[w][i, j, 0] = raw[k]
    args = keys, np.zeros((n, 2)), .1, centers, np.full(3, .1), centers, cases, saved, labels, labels, starts
    result = C.replay(*args)
    assert result["preferred"] == "Visual" and result["results"][1]["Seven"]["mapping"] == [2, 0, 1]
    saved["chosen"][1, 2, 0] = 2
    with pytest.raises(AssertionError):
        C.replay(*args)
