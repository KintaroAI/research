"""Task 00416. Synthetic checks for three-model trials and the first Breakout interval."""
import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import thirdworld_check as C
import tencontest as train


def test_original_order_is_recovered_per_cycle():
    original = np.arange(6*2*3, dtype=np.uint8).reshape(6, 2, 3)
    current = original[[0, 2, 1, 3, 5, 4]]
    prior = current.copy()
    want = hashlib.sha256(original).hexdigest()
    assert C.reordered_digest(current) == want
    np.testing.assert_array_equal(current, prior)
    current[-1, 0, 1] += 1
    assert C.reordered_digest(current) != want
    with pytest.raises(ValueError, match="Partial"):
        C.reordered_digest(current[:-1])


def test_sole_outsider_and_delayed_admission():
    ids = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]], np.uint8)
    log = dict(origin=np.array([40, 56, 72], np.int64), ids=ids,
               errors=np.array([[.2, .1, .2], [.1, .2, .05], [.1, .2, .01]], np.float32),
               mean=np.full(3, .1, np.float32),
               after=np.array([[1, 0], [2, 1], [0, 2]], np.uint8),
               writes=np.repeat(ids[:, :2], [17, 16, 16], axis=0),
               losses=np.zeros((49, 2, 2), np.float32))
    assert C.trio(log) == 2
    with patch.object(C.previous, "N", 3):
        times, _, writes, entries, flips = C.previous.routing(log, ids[0, :2], end=80)
    assert times.tolist() == [48, 64, 80] and (entries, flips) == (2, 1)
    assert writes[64-32].tolist() == [1, 0] and writes[65-32].tolist() == [2, 1]
    assert writes[-1].tolist() == [2, 1]
    assert C.previous.N == 5 and C.audit.MODELS == 10
    log["after"][0, 1] = 2
    with pytest.raises(ValueError, match="strictly"):
        C.trio(log)
    ids[2, 2] = 1
    with pytest.raises(ValueError, match="three-model"):
        C.trio(log)


class DummyVision:
    @staticmethod
    def codes(images):
        return images[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))

    def ahead_block(self, z):
        return self.bias[None]


def toy():
    net = Constant()
    bank = train.M.Bank(net, 3, 2)
    for i, bias in enumerate((.1, .2, .01)):
        bank.rows[i, 0].fill_(bias)
        bank.rows[i, 1].fill_(.0001*(i+1))
        bank.rows[i, 2].fill_(.001*(i+1))
        bank.steps[i] = i+20
    return train.Pair(DummyVision(), net, bank, graph=False)


def test_switch_with_prior_moments_and_newcomer_entry(tmp_path):
    # The synthetic fixture has a pre-switch prefix and a stop halfway between verdicts.
    start, stop = 4000, 4036
    tape = torch.zeros((stop-start+31, 64, 64), dtype=torch.uint8)
    tape[:31] = 1
    origin = np.arange(40, stop-7, 16)
    n = len(origin)
    log = dict(origin=origin, ids=np.zeros((n, 3), np.uint8), errors=np.zeros((n, 3), np.float32),
               after=np.zeros((n, 2), np.uint8), mean=np.zeros(n, np.float32), samples={},
               writes=np.zeros((stop-31, 2), np.uint8), losses=np.zeros((stop-31, 2, 2), np.float32))
    pair, active = toy(), [0, 1]
    for t in range(start+1, stop+1):
        end = t-start+31
        if t % 16 == 8:
            j = (t-40)//16
            ids = active+[3-sum(active)]
            pred = pair.issue(tape[None, end-24:end], ids)
            log["ids"][j] = ids
            log["samples"][j] = (pred*255).round().byte().numpy()
        pair.activate(active)
        log["writes"][t-32] = active
        log["losses"][t-32] = pair.step(tape[None, end-32:end]).numpy()
        if t % 16 == 0:
            scores = train.errors(torch.cat((pred, pred[:2].mean(0, keepdim=True))),
                                  tape[None, end-8:end])
            log["errors"][j], log["mean"][j] = scores[:3], scores[3]
            active = C.audit.verdict(ids, scores[:3])
            log["after"][j] = active
    state = dict(weights=[hashlib.sha256(x).hexdigest() for x in pair.bank.rows[:, 0].numpy()],
                 steps=pair.bank.steps.tolist(), active=active)
    (tmp_path/f"state_{stop}.json").write_text(json.dumps(state))
    other = toy()
    result = C.replay(other, [0, 1], tape, start, stop, log)
    assert 2 in result and torch.equal(other.bank.rows, pair.bank.rows)
    C.checkpoint(tmp_path, stop, other.bank, result)
    other.bank.steps[2] -= 1
    with pytest.raises(ValueError, match="Replayed state"):
        C.checkpoint(tmp_path, stop, other.bank, result)
