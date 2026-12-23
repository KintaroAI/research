"""Task 00415. Synthetic cases for the causal contest and private optimizer audit."""
import numpy as np
import pytest
import torch

import newcomer_check as C
import tencontest as train


def test_five_seat_queue_tie_and_admission_on_last_tick():
    first = np.array([0, 1], np.uint8)
    # The seeded draws from [2, 3, 4] are 2, 4, 3. One reorder, then a tie.
    log = dict(origin=np.array([40, 56, 72], np.int64),
               ids=np.array([[0, 1, 2], [1, 0, 4], [1, 0, 3]], np.uint8),
               errors=np.array([[.2, .1, .3], [.1, .2, .2], [.1, .2, .05]], np.float32),
               mean=np.full(3, .1, np.float32),
               after=np.array([[1, 0], [1, 0], [3, 1]], np.uint8),
               writes=np.repeat(np.array([[0, 1], [1, 0]], np.uint8), [17, 32], 0),
               losses=np.zeros((49, 2, 2), np.float32))
    times, pairs, writes, wins, flips = C.routing(log, first, end=80)
    assert times.tolist() == [48, 64, 80] and (wins, flips) == (1, 1)
    assert 3 not in writes and pairs[-1].tolist() == [3, 1]
    assert C.audit.MODELS == 10
    log["writes"][48-32] = [1, 0]
    with pytest.raises(AssertionError):
        C.routing(log, first, end=80)
    log["ids"][1, 2] = 2
    with pytest.raises(ValueError, match="entrants"):
        C.routing(log, first, end=80)


def test_rounding_tolerance_for_forecasts_and_incumbent_mean():
    t = np.arange(40, 2200, 16)
    indices = np.flatnonzero((np.arange(len(t)) % 10 == 0) | (t % 2000 < 160) | (t % 2000 >= 1952))
    frames = np.full((2220, 64, 64), 123, np.uint8)
    rows = dict(indices=indices, pixels=np.full((len(indices), 3, 8, 64, 64), 123, np.uint8))
    rows["pixels"][:, 0] += 10
    rows["pixels"][:, 1] -= 10
    log = dict(origin=t, errors=np.tile((np.array([10, 10, .5])/255)**2, (len(t), 1)),
               mean=np.zeros(len(t)))
    assert len(C.samples(rows, log, frames)) == len(indices)
    log["mean"][0] = .001
    with pytest.raises(ValueError, match="forecast"):
        C.samples(rows, log, frames)
    log["mean"][0] = 0.
    rows["pixels"][-1, 2] += 2
    with pytest.raises(ValueError, match="forecast"):
        C.samples(rows, log, frames)


def test_extend_window_for_nearby_admission():
    log = dict(origin=np.array([5992, 6200, 6600]), ids=np.tile([0, 1, 4], (3, 1)),
               after=np.tile([0, 4], (3, 1)))
    assert C.span(log, 6000) == 224
    log["after"][1] = [0, 1]
    assert C.span(log, 6000) == 192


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
        self.bias = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))

    def ahead_block(self, history):
        return self.bias[None]


def toy():
    net = Predictor()
    bank = train.M.Bank(net, 5, 2)
    for i, bias in enumerate((.1, .2, .01, .3, .4)):
        bank.rows[i, 0].fill_(bias)
        bank.rows[i, 1].fill_(.0001*i)
        bank.rows[i, 2].fill_(.001*i)
        bank.steps[i] = i+20
    return train.Pair(Vision(), net, bank, graph=False)


def test_later_private_update_crosses_world_cut_and_uses_archived_challengers():
    pair = toy()
    start, stop = 6000, 6192
    frames = torch.zeros((stop-start+31, 64, 64), dtype=torch.uint8)
    frames[:31] = 1
    origin = np.arange(40, stop, 16)
    n = len(origin)
    log = dict(origin=origin, ids=np.zeros((n, 3), np.uint8), errors=np.zeros((n, 3), np.float32),
               after=np.zeros((n, 2), np.uint8), mean=np.zeros(n, np.float32), samples={},
               writes=np.zeros((stop-31, 2), np.uint8), losses=np.zeros((stop-31, 2, 2), np.float32))
    active = [0, 1]
    for tick in range(start+1, stop+1):
        j, end = (tick-40)//16, tick-start+31
        if tick % 16 == 8:
            ids = active+[next(k for k in range(5) if k not in active)]
            pred = pair.issue(frames[None, end-24:end], ids)
            log["ids"][j] = ids
            log["samples"][j] = (pred*255).round().byte().numpy()
        pair.activate(active)
        log["writes"][tick-32] = active
        log["losses"][tick-32] = pair.step(frames[None, end-32:end]).numpy()
        if tick % 16 == 0:
            preds = torch.cat((pred, pred[:2].mean(0, keepdim=True)))
            scores = train.errors(preds, frames[None, end-8:end])
            j = (tick-48)//16
            log["errors"][j], log["mean"][j] = scores[:3], scores[3]
            active = C.audit.verdict(ids, scores[:3])
            log["after"][j] = active
    replay = toy()
    assert C.segment(replay, [0, 1], frames, start, log) == (12, 1)
    assert torch.equal(replay.bank.rows, pair.bank.rows)
    assert torch.equal(replay.bank.steps, pair.bank.steps)
    log["losses"][-1, 0, 0] += 1
    with pytest.raises(AssertionError):
        C.segment(toy(), [0, 1], frames, start, log)
