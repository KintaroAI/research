"""CPU parity against the flat training bank and forecasts scored at issue from a known tape."""
import numpy as np
import pytest
import torch

import livefive
import livefive_replay as replay
from twenty_model import Trainer


class Vision:
    @staticmethod
    def codes(frames):
        return frames[:, :, :1, :1].float().reshape(1, -1, 4, 1, 1)/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(4, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros(2, 1, 1, 1))

    def ahead_block(self, z):
        return z[:, -2:]*self.scale + self.bias


def movie(stride, skip):
    """Use scripted assignments to exercise every optimizer independently of policy."""
    frames = np.random.default_rng(324).integers(0, 256, (504, 64, 64), dtype=np.uint8)
    tape = torch.from_numpy(frames)
    codec, net = Vision(), Predictor().eval().requires_grad_(False)
    learners = [Trainer(codec, net, None, graph=False) for _ in range(5)]
    for j, learner in enumerate(learners):
        w, m, v = learner.bank.rows[0]
        w.fill_(.02*j)
        m.fill_(.004*j)
        v.fill_(.001*(1+j))
        learner.bank.steps.fill_(900480+j)

    def snapshot():
        state = np.stack([t.bank.rows[0].numpy() for t in learners])
        clocks = np.array([t.bank.steps.item() for t in learners], np.int64)
        return state[:, 0], state[:, 1:], clocks

    initial = snapshot()
    times = range(32, len(tape)+1, stride)
    chosen = np.arange(len(times), dtype=np.uint8) % 5
    active = np.roll(chosen, 1)
    active[0] = 0
    writes = np.repeat(chosen, stride)[:len(tape)-31]
    if skip:
        writes[::skip] = 5
    scores, live = [], []
    losses = np.zeros((len(writes), 2), np.float32)
    for t in range(24, 501):
        if t >= 32 and writes[t-32] < 5:
            learner = learners[writes[t-32]]
            losses[t-32] = learner.step(tape[None, t-32:t])[2:4].numpy()
        if t+8 in times:
            issued = livefive.issue(codec, learners, tape[None, t-24:t])
            # Compare now to future tape pixels. This avoids sharing the verifier's delay logic.
            scores.append(livefive.measure(codec, issued, tape[None, t:t+8]))
            slot = active[len(live)]
            live.append((issued[1][slot, 0]*255).round().clamp(0, 255).byte().numpy())
    trace = dict(chosen=chosen, active=active, writes=writes, scores=np.stack(scores), losses=losses)
    return codec, net, frames, initial, snapshot(), trace, np.stack(live)


@pytest.mark.parametrize("stride,skip", [(16, None), (8, 3)])
def test_delayed_scores_exact_states_and_read_only_inputs(stride, skip):
    args = movie(stride, skip)
    _, net, frames, initial, reference, trace, _ = args
    assert len(trace["scores"]) == (60 if skip else 30)
    copies = [a.copy() for a in (*initial, *reference)]
    if stride == 8:
        # The last forecast was already shown at tick 496, but its target
        # arrives after the reference snapshot. Never read those pixels.
        frames[500:] = 255
        trace["scores"][-1] += 1
        trace["losses"][469:] += 1
    with torch.inference_mode():
        count = replay.verify(*args, stride=stride)
    assert count == (312 if skip else 469)
    for a, saved in zip((*initial, *reference), copies, strict=True):
        np.testing.assert_array_equal(a, saved, strict=True)
    for p in net.parameters():
        assert p.grad is None and not p.requires_grad and not p.count_nonzero()


@pytest.fixture(scope="module")
def example():
    return movie(16, 1)


@pytest.mark.parametrize("field", ["weights", "moments", "clocks", "live", "scores", "losses",
                                    "active", "writes"])
def test_corruption_detected(example, field):
    codec, net, frames, initial, state, trace, live = example
    state = [a.copy() for a in state]
    trace = {k:v.copy() for k, v in trace.items()}
    live = live.copy()
    if field == "live":
        live[-1, 7, 63, 63] ^= 1
    elif field in ("writes", "active"):
        trace[field][0] = 2
    elif field == "scores":
        trace[field][0, 4, 1] += .01  # A challenger that did not provide the live clip.
    elif field == "losses":
        trace[field][0, 1] = 1  # Skipped update must have zero losses.
    else:
        state[("weights", "moments", "clocks").index(field)].flat[-1] += 1
    with pytest.raises(AssertionError):
        replay.verify(codec, net, frames, initial, state, trace, live)
