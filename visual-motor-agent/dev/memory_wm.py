"""Task 00182. One recurrent grid beside the most recent six four-frame grids.

Carry keeps updating its state. Recent starts from zero before the newest six
grids. Each forecast advances a private context, leaving the stream unchanged.
"""
from collections import deque
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import clip_train as C
import latent_wm as L


HISTORY = 64
RECENT = 6
MODES = ("carry", "recent")
GAPS = np.array([0, 0, 0, 0, 8, 16, 24, 32], dtype=np.uint8)


class Memory(nn.Module):
    """Share one GRU across the 16 cells. The convolution mixes neighbors in each input."""

    def __init__(self, code):
        super().__init__()
        self.mix = nn.Conv2d(code + 1, code, 3, padding=1)
        self.gru = nn.GRU(code, code)

    def forward(self, grids, missing, state=None):
        b, t, c, h, w = grids.shape
        flag = missing[:, :, None, None, None].expand(b, t, 1, h, w)
        x = torch.cat([grids, flag.to(grids.dtype)], 2).flatten(0, 1)
        x = F.silu(self.mix(x)).reshape(b, t, c, h, w)
        # Time first, with each spatial position in a separate batch lane.
        x = x.permute(1, 0, 3, 4, 2).reshape(t, b * h * w, c)
        if state is not None:
            state = state.permute(0, 2, 3, 1).reshape(1, b * h * w, c)
        _, state = self.gru(x, state)
        return state.reshape(b, h, w, c).permute(0, 3, 1, 2)


class Model(L.Model):
    def __init__(self, cfg):
        if cfg.get("memory") not in MODES:
            raise ValueError("Choose --memory carry or recent")
        if cfg.get("joint") != 1 or cfg.get("two_blocks") or cfg.get("refine_steps"):
            raise ValueError("Use --joint 1 with one forecast block and one pass")
        super().__init__(cfg)
        p = self.predictor
        if (self.clip, self.block, self.grid, p.window, p.tokens, p.code) != (4, 8, 4, 8, 16, 64):
            raise ValueError("Expected 64 pixel frames, --clip 4 --block 8 --window 32 --tokens 16 --code 64")
        self.train_window = HISTORY + self.block
        self.carry = cfg["memory"] == "carry"
        # Initialize Eight first. Its existing eight temporal positions stay intact.
        extra = torch.empty_like(p.when[:1]).normal_(std=L.WIDE if self.cfg["wide"] else .02)
        p.when = nn.Parameter(torch.cat([extra, p.when.detach()]))
        p.window += 1
        positions = torch.arange(p.window).repeat_interleave(p.tokens)
        p.mask = positions[None, :] <= positions[:, None]
        p.memory = Memory(p.code)
        self.mask_rng = np.random.default_rng([torch.initial_seed(), 182])
        self.mask_log = bytearray()

    def advance(self, ctx, grids, missing=None):
        """Return (state, direct input grids, missing flags). Never mutate an earlier context."""
        if missing is None:
            missing = grids.new_zeros(grids.shape[:2], dtype=torch.bool)
        else:
            grids = grids.masked_fill(missing[:, :, None, None, None], 0)
        if ctx is None:
            state, recent, flags = None, grids, missing
        else:
            state, recent, flags = ctx
            recent = torch.cat([recent, grids], 1)
            flags = torch.cat([flags, missing], 1)
        recent, flags = recent[:, -RECENT:], flags[:, -RECENT:]
        if self.carry:
            state = self.predictor.memory(grids, missing, state)
        else:
            state = self.predictor.memory(recent, flags)
        return state, recent, flags

    def advance_gap(self, ctx, gap):
        """Advance through an additional gap measured in frames, without reading any pixels."""
        if gap < 0 or gap % self.clip:
            raise ValueError("Gap must be a nonnegative multiple of four frames")
        if gap == 0:
            return ctx
        z = ctx[1]
        shape = (len(z), gap // self.clip)
        return self.advance(ctx, z.new_zeros(*shape, *z.shape[2:]), z.new_ones(shape, dtype=torch.bool))

    def context(self, frames, gap=0):
        """Read all supplied frames, aligning clips backwards from the last, then append a gap."""
        if not frames.size(1):
            raise ValueError("At least one observed frame is required")
        pad = -frames.size(1) % self.clip
        if pad:
            frames = torch.cat([frames[:, :1].expand(-1, pad, -1, -1), frames], 1)
        return self.advance_gap(self.advance(None, self.codes(frames)), gap)

    def predict(self, ctx):
        state, recent, _ = ctx
        if recent.size(1) < RECENT:
            # At birth keep memory in slot zero and the newest clip in slot six.
            recent = F.pad(recent, (0, 0, 0, 0, 0, 0, RECENT - recent.size(1), 0))
        return self.block_codes(torch.cat([state[:, None], recent], 1))

    @torch.no_grad()
    def roll(self, ctx, H):
        """Decode H frames. All feedback is in code space."""
        out = []
        for tick in range(0, H, self.block):
            block = self.predict(ctx)
            out.append(block)
            if tick + self.block < H:
                ctx = self.advance(ctx, block)
        grids = torch.cat(out, 1)[:, :(H + self.clip - 1) // self.clip]
        return (self.paint(grids)[:, :H] * 255).round().clamp(0, 255).byte()

    @torch.no_grad()
    def dream(self, frames, H, decode="mode", gen=None, passes=1):
        if decode != "mode" or passes != 1:
            raise ValueError("Use deterministic single-pass forecasts")
        return self.roll(self.context(frames), H)

    def draw_gaps(self, batch):
        gaps = GAPS[self.mask_rng.integers(len(GAPS), size=batch)]
        self.mask_log.extend(gaps.tobytes())
        return gaps

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected a window of {self.train_window} frames")
        x = frames.float() / 255
        observed = self.codes(frames[:, :HISTORY])
        target = self.codes(frames[:, HISTORY:])
        rec = F.mse_loss(self.paint(torch.cat([observed, target], 1)), x)
        missing = None
        if self.training:
            gaps = torch.as_tensor(self.draw_gaps(len(frames)), device=frames.device)
            remaining = torch.arange(HISTORY, 0, -self.clip, device=frames.device)
            missing = remaining[None, :] <= gaps[:, None]
        ctx = self.advance(None, observed, missing)
        pred = self.predict(ctx)
        last = ctx[1][:, -1:].detach().expand_as(target)
        self.last["hold"] = F.mse_loss(last, target.detach()).item()
        return rec, F.mse_loss(pred, target.detach()), F.mse_loss(self.paint(pred), x[:, HISTORY:])


class Stream:
    """One state per clip alignment. Each observation completes exactly one of the four."""

    def __init__(self, model):
        self.model = model
        self.frames = deque(maxlen=model.clip)
        self.phases = [None] * model.clip
        self.index = -1

    @torch.no_grad()
    def observe(self, frame):
        self.frames.append(frame.clone())
        while len(self.frames) < self.model.clip:
            self.frames.append(self.frames[0])
        self.index = (self.index + 1) % self.model.clip
        grids = self.model.codes(torch.stack(list(self.frames), 1))
        self.phases[self.index] = self.model.advance(self.phases[self.index], grids)

    def dream(self, H):
        if self.index < 0:
            raise ValueError("Observe a frame before dreaming")
        return self.model.roll(self.phases[self.index], H)

    def next_frame(self, frame):
        self.observe(frame[None])
        return self.dream(1)[0, 0]


class Latent(C.Latent):
    model_type = Model

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep = HISTORY

    def reset(self, n):
        self.stream = Stream(self.model)
        self.body = None

    def observe(self, frame, body, move):
        self.stream.observe(torch.as_tensor(np.ascontiguousarray(frame, dtype=np.uint8), device=self.device))
        self.body = np.array(body, dtype=np.float32, copy=True)

    def dream(self, H, moves=None, frames=True):
        self.passes.append(1.)
        bodies = np.repeat(self.body[:, None], H, 1)
        return self.stream.dream(H).cpu().numpy() if frames else None, bodies


def life(config, seed, out, *, memory, **options):
    model = L.life(config, seed, out, model_factory=Model, live_factory=Stream, memory=memory, **options)
    (Path(out) / "mask.sha256").write_text(hashlib.sha256(model.mask_log).hexdigest() + "\n")
    return model


def load(path, device="cpu"):
    return C.load(Model, path, device)


if __name__ == "__main__":
    life(**C.life_args(__doc__, memory=dict(choices=MODES, required=True)))
