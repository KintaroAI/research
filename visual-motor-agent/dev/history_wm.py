"""Task 00202. Two summaries of older clips followed by six detailed recent grids."""
import torch
from torch import nn

import clip_train as C
import latent_wm as L


MODES = ("pooled", "recent")
GROUPS = 2
PER_GROUP = 5
RECENT = 6
HISTORY = GROUPS * PER_GROUP + RECENT


class Model(L.Model):
    def __init__(self, cfg):
        c = dict(L.DEFAULT, **cfg)
        if c.get("history") not in MODES:
            raise ValueError("Choose --history pooled or recent")
        if (c["clip"], c["block"], c["window"], c["tokens"]) != (4, 8, 72, 16):
            raise ValueError("Use --clip 4 --block 8 --window 72 --tokens 16")
        if c["joint"] != 1 or c["two_blocks"]:
            raise ValueError("Use --joint 1 and --two_blocks 0")

        # Initialize Eight first. Keep its six recent and two future positions intact.
        super().__init__(dict(c, window=RECENT * c["clip"] + c["block"]))
        self.train_window = self.cfg["window"] = c["window"]
        p = self.predictor
        extra = torch.empty_like(p.when[:GROUPS]).normal_(std=L.WIDE if c["wide"] else .02)
        p.when = nn.Parameter(torch.cat([extra, p.when.detach()]))
        p.window += GROUPS
        t = torch.arange(p.window).repeat_interleave(p.tokens)
        p.mask = t[None, :] <= t[:, None]

    def compress(self, z):
        """Summarize the two oldest 20-frame spans, aligning to the newest real or predicted grid."""
        b, n, *shape = z.shape
        if not 1 <= n <= HISTORY:
            raise ValueError("Expected one to sixteen grids")
        if n < HISTORY:
            z = torch.cat([z.new_zeros(b, HISTORY - n, *shape), z], 1)
        if self.cfg["history"] == "pooled":
            old = z[:, :-RECENT].reshape(b, GROUPS, PER_GROUP, *shape).mean(2)
        else:
            old = z.new_zeros(b, GROUPS, *shape)
        return torch.cat([old, z[:, -RECENT:]], 1)

    def block_codes(self, z, passes=1, gen=None):
        # The inherited rollout stores uncompressed grids and calls us afresh for each block.
        return super().block_codes(self.compress(z), passes, gen)

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected {self.train_window} training frames")
        return super().losses(frames)


def life(config, seed, out, *, history, **options):
    return L.life(config, seed, out, model_factory=Model, history=history, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


if __name__ == "__main__":
    life(**C.life_args(__doc__, history=dict(choices=MODES, required=True)))
