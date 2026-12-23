"""CPU test of exact private-state parity and recorded evidence across a boundary."""
import numpy as np
import pytest
import torch

import tencontest as train
import tencontest_grad as audit


class Vision:
    @staticmethod
    def codes(x):
        return x[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(4, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros(2, 1, 1, 1))

    def ahead_block(self, history):
        return history[:, -2:]*self.scale+self.bias


def fixture():
    net = Predictor().eval().requires_grad_(False)
    bank = train.M.Bank(net, 10, 2)
    for i, row in enumerate(bank.rows):
        row[0].fill_(i*.01)
        bank.steps[i] = 8000+i
        row[1].fill_(.002*i)
        row[2].fill_(.005*(i+1))
    pair = train.Pair(Vision(), net, bank, graph=False)
    policy = train.Contest()
    policy.active = [5, 7]
    return pair, policy


def test_ordinary_recovers_all_clocks_moments_and_weights():
    pair, policy = fixture()
    tape = torch.randint(256, (96, 64, 64), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(11))
    initial = pair.bank.steps.clone()
    assert audit.segment(pair, policy, tape, 0, 96, None) == (4, 1)
    assert (pair.bank.steps-initial).sum() == 2*(96-31)
    direct = audit.Ordinary(pair)
    pair.bank.rows[9, 2, 0] += 1
    with pytest.raises(AssertionError, match="exp_avg_sq"):
        direct.compare(pair.bank, 96)


@pytest.fixture(scope="module")
def later():
    """Construct the archive in advance, scoring forecasts immediately for the fixture."""
    pair, policy = fixture()
    start = 6000
    tape = torch.randint(256, (start+96, 64, 64), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(12))
    n = (len(tape)-32)//16
    log = dict(origin=np.zeros(n, np.int64), ids=np.zeros((n, 3), np.uint8),
               errors=np.zeros((n, 3), np.float32), mean=np.zeros(n, np.float32),
               after=np.zeros((n, 2), np.uint8), samples={})
    log["losses"] = np.zeros((len(tape)-31, 2, 2), np.float32)
    log["writes"] = np.zeros((len(tape)-31, 2), np.uint8)
    for tick in range(start+1, len(tape)+1):
        if tick % 16 == 8:
            j = (tick-40)//16
            ids = policy.entrants()
            pred = pair.issue(tape[None, tick-24:tick], ids)
            scores = train.errors(torch.cat([pred, pred[:2].mean(0, keepdim=True)]),
                                  tape[None, tick:tick+8])
            log["ids"][j] = np.array(ids, np.uint8)
            log["origin"][j] = tick
            log["errors"][j] = scores[:3]
            log["mean"][j] = scores[3]
            if j % 2:
                log["samples"][j] = (pred*255).round().clip(0, 255).byte().numpy()
        pair.activate(policy.active)
        log["writes"][tick-32] = policy.active
        log["losses"][tick-32] = pair.step(tape[None, tick-32:tick]).numpy()
        if tick % 16 == 0:
            policy.decide(ids, scores[:3])
            log["after"][j] = np.array(policy.active, np.uint8)
    return tape[start-31:], log, pair.bank.rows


def test_later_uses_past_frames_and_real_trial_ids(later):
    tape, log, expected = later
    pair, policy = fixture()
    assert audit.segment(pair, policy, tape, 6000, 6096, log)[0] == 6
    assert torch.equal(pair.bank.rows, expected)


@pytest.mark.parametrize("key", ["samples", "mean", "errors", "writes", "losses"])
def test_corrupt_archived_value_fails(later, key):
    tape, original, _ = later
    log = dict(original)
    log[key] = original[key].copy()
    if key in ("losses", "writes"):
        log[key][-1].flat[0] += 1
    else:
        log[key][373] = original[key][373]+1
    with pytest.raises((AssertionError, ValueError)):
        audit.segment(*fixture(), tape, 6000, 6096, log)
