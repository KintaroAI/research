"""Task 00203. Three candidate continuations and a learned categorical forecast."""
import torch
from torch import nn
from torch.nn import functional as F

import clip_train as C
import latent_wm as L

K = 3


class Model(L.Model):
    def __init__(self, cfg):
        super().__init__(cfg)
        c = self.cfg
        if (c["block"], c["window"], c["clip"], c["joint"], self.two_blocks) != (8, 32, 4, 1, 0):
            raise ValueError("Expected one eight-frame block and 24 observed frames")
        if c.get("objective") not in ("average", "winner"):
            raise ValueError("Choose --objective average or winner")
        p = self.predictor
        p.branches = nn.Parameter(torch.randn(K, 1, c["d_model"])*.1)
        # Distinct predictions at initialization, including at the first training update.
        nn.init.normal_(p.out.weight, std=.001)
        features = 6 * c["code"] * self.grid**2
        p.route = nn.Sequential(nn.Linear(features, 64), nn.SiLU(), nn.Linear(64, K))

    def candidates(self, z):
        """Only the future slots receive a branch embedding. The router sees observations only."""
        b, n = z.shape[:2]
        if not 1 <= n <= 6:
            raise ValueError("Use one to six history grids")
        p = self.predictor
        h = F.pad(z, (0, 0, 0, 0, 0, 0, 6-n, 0)).flatten(1)
        logits = p.route(h.detach())
        offsets = F.pad(p.branches.expand(K, 2, -1), (0, 0, n, 0)).repeat(b, 1, 1)
        change = p.ahead_block(z.repeat_interleave(K, 0), condition=offsets)
        return z[:, None, -1:] + change.unflatten(0, (b, K)), logits

    def block_codes(self, z, passes=1, gen=None):
        if passes != 1:
            raise ValueError("Single-pass branches")
        candidates, logits = self.candidates(z)
        if gen is None:
            index = logits.argmax(1)
        else:
            index = torch.multinomial(logits.softmax(1), 1, generator=gen).squeeze(1)
        return candidates[torch.arange(len(z), device=z.device), index]

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected {self.train_window} frames")
        x = frames.float()/255
        past = self.codes(frames[:, :-self.block])
        target = self.codes(frames[:, -self.block:])
        rec = F.mse_loss(self.paint(torch.cat([past, target], 1)), x)
        self.last["hold"] = F.mse_loss(past[:, -1:].detach().expand_as(target), target.detach()).item()
        pred, logits = self.candidates(past)
        images = self.paint(pred.flatten(0, 1)).unflatten(0, (len(x), K))
        code = (pred-target[:, None].detach()).square().flatten(2).mean(-1)
        pixels = (images-x[:, None, -self.block:]).square().flatten(2).mean(-1)
        best = (code + self.cfg["pix"]*pixels).detach().argmin(1)
        weights = torch.full_like(code, 1/K)
        if self.cfg["objective"] == "winner":
            weights = .1*weights + .9*F.one_hot(best, K)
        # The routing loss only updates the router. Both objectives use it.
        routing = F.cross_entropy(logits, best)
        return rec, (weights*code).sum(1).mean() + .01*routing, (weights*pixels).sum(1).mean()


class Latent(C.Latent):
    model_type = Model


def load(path, device="cpu"):
    return C.load(Model, path, device)


if __name__ == "__main__":
    L.life(**C.life_args(__doc__, objective=dict(choices=("average", "winner"), required=True)),
           model_factory=Model)
