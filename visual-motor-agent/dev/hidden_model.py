"""Task 00286. Outcome feedback for a persistent choice at each matched opening."""
from typing import NamedTuple

import numpy as np
import torch

from stream_model import frame


class Feedback(NamedTuple):
    after: int
    probe: bool
    learn: int


def revise(slot, current, frozen, spare, threshold):
    """Consume the outcome only after the current prediction is committed.

    Both candidates can fail while the new branch is learning. Keep giving
    the spare examples in that case even if it lost to the frozen path.
    """
    if current not in (-1, slot) or slot < 0:
        raise ValueError("Unexpected path")
    active = frozen if current == -1 else spare
    if active <= threshold:
        return Feedback(current, False, current)
    other = spare if current == -1 else frozen
    after = (slot if current == -1 else -1) if other < active else current
    return Feedback(after, True, slot if after == slot or other > threshold else -1)


def follow(order, match, start, frozen, spare, threshold):
    """Evaluate a frozen pair of choices in order, without changing the checkpoint."""
    state = dict(start)
    route = np.full(len(match), -1, dtype=np.int8)
    for i in order:
        slot = int(match[i])
        if slot < 0:
            continue
        current = state[slot]
        route[i] = current
        state[slot] = revise(slot, current, frozen[i], spare[i], threshold).after
    return route


def losses(y, video, batch):
    latent = (y-batch["target"]).square().mean((1,2))
    image = (video-batch["pixels"].float()/255.).square().mean((1,2,3))
    return latent+image


class Candidate:
    """Independent predictions with fixed weights up to the next possible update.

    Only the decision after observing the target may inspect a challenger.
    Computing candidate forecasts in advance does not save inference work.
    """
    def __init__(self, trainer):
        self.trainer = trainer
        self.calls = 0
        self.graph = None

    def forward(self):
        batch = self.trainer.batch
        y, video = self.trainer.predict(batch)
        return losses(y, video, batch), frame(video)

    @torch.no_grad()
    def __call__(self, sample):
        n = len(sample["p"])
        for k,v in self.trainer.batch.items():
            v[:n].copy_(sample[k])
            if n < len(v):
                v[n:].copy_(sample[k][:1].expand_as(v[n:]))
        self.calls += 1
        if self.calls <= 5:
            errors, images = self.forward()
        else:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                    self.output = self.forward()
            self.graph.replay()
            errors, images = self.output
        # The CPU controller consumes only the prefix with real observations.
        return errors[:n].cpu().tolist(), images[:n]
