"""Task 00183. Camera motion as an optional, time-aligned second input.

A command is (dx, dy) in pixels, positive right and down. At index t it takes
the camera from frame t-1 to frame t. Only commands can be given in advance.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import clip_train as C
import latent_wm as L

DIRECTIONS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (-1, -1), (-1, 1), (1, -1)], np.int64)


def script(length, seed):
    rng = np.random.default_rng(seed)
    moves = np.zeros((length, 2), np.int64)
    t = 1
    while t < length:
        end = t + rng.integers(4, 17)
        if rng.integers(4):
            direction = rng.integers(len(DIRECTIONS))
            speed = rng.integers(1, 3) if direction < 4 else 1
            moves[t:end] = speed * DIRECTIONS[direction]
        t = end
    return moves


def translate(images, offsets):
    """Read the whole torus at integer offsets. Negative offsets undo a camera shift."""
    images, offsets = np.asarray(images), np.asarray(offsets)
    if not np.issubdtype(offsets.dtype, np.integer) or offsets.shape[-1:] != (2,):
        raise ValueError("Expected integer camera offsets ending in (dx, dy)")
    rows, cols = images.shape[-2:]
    offsets = np.broadcast_to(offsets, images.shape[:-2] + (2,)).reshape(-1, 2)
    x = (np.arange(cols)[None] + offsets[:, 0, None]) % cols
    y = (np.arange(rows)[None] + offsets[:, 1, None]) % rows
    flat = images.reshape(-1, rows, cols)
    return flat[np.arange(len(flat))[:, None, None], y[:, :, None], x[:, None, :]].reshape(images.shape)


class View:
    def __init__(self, steps, seed):
        self.script = script(steps + 8, [seed, 183])
        self.offsets = self.script.cumsum(0)
        self.moves = None
        self.draws = hashlib.sha256()

    def observe(self, model, tick, frame):
        i = tick - 1
        if self.moves is None:
            self.moves = torch.from_numpy(self.script).to(device=frame.device, dtype=torch.float32)
        # The online metric predicts frame i from frames up to i-1 and known commands.
        model.plan = self.moves[max(0, i-24):i+8][None]
        dx, dy = map(int, self.offsets[i])
        return torch.roll(frame, (-dy, -dx), (-2, -1))

    def replay(self, model, starts, sample):
        self.draws.update(np.asarray(starts, dtype="<i8").tobytes())
        d = self.moves.device
        indices = torch.as_tensor(starts, device=d)[:, None] + torch.arange(sample, device=d)
        model.plan = self.moves[indices]


class Model(L.Model):
    def __init__(self, cfg):
        if cfg.get("commands") not in (0, 1) or not cfg.get("joint") or cfg.get("two_blocks"):
            raise ValueError("Choose --commands 0 or 1 and one joint forecast block")
        super().__init__(cfg)
        if (self.clip, self.block, self.train_window) != (4, 8, 32):
            raise ValueError("Expected 24 frames of history and eight future frames in four-frame clips")
        d = self.cfg["d_model"]
        self.predictor.command = nn.Sequential(nn.Linear(9, d), nn.SiLU(), nn.Linear(d, d))
        self.plan = None

    def condition(self, moves, shown):
        """One time embedding per clip. An absent channel contributes exactly zero."""
        b, length, _ = moves.shape
        visible = torch.as_tensor(shown, device=moves.device, dtype=torch.bool).expand(b)
        flag = (visible & bool(self.cfg["commands"])).view(b, 1, 1).expand(b, length//4, 1)
        x = moves.float().reshape(b, length//4, 8) / 2
        x = torch.cat([torch.where(flag, x, 0.), flag.float()], -1)
        y = self.predictor.command(x)
        return torch.where(flag, y, 0.)

    def predict(self, past, moves, shown):
        cond = self.condition(moves, shown)
        return past[:, -1:] + self.predictor.ahead_block(past, condition=cond)

    def losses(self, frames, lead=0):
        if lead or frames.shape[1] != 32 or self.plan is None or self.plan.shape != (*frames.shape[:2], 2):
            raise ValueError("Need matching 32-frame samples and replayed commands")
        history, target = self.codes(frames[:, :24]), self.codes(frames[:, 24:])
        x = frames.float() / 255
        rec = F.mse_loss(self.paint(torch.cat([history, target], 1)), x)
        available = torch.rand(len(frames), device=frames.device) >= .125 if self.training else True
        pred = self.predict(history, self.plan, available)
        self.last["hold"] = F.mse_loss(history[:, -1:].detach().expand_as(target), target.detach()).item()
        return rec, F.mse_loss(pred, target.detach()), F.mse_loss(self.paint(pred), x[:, 24:])

    @torch.no_grad()
    def forecast(self, frames, moves, H, shown=True):
        """Use up to 24 initial frames and a complete command plan through the final block."""
        n = frames.size(1)
        if H <= 0 or not 1 <= n <= 24 or moves.shape != (len(frames), n + 8*((H+7)//8), 2):
            raise ValueError("Expected an observation prefix and commands through each complete forecast block")
        z = self.history(frames)
        if n % 4:
            moves = F.pad(moves, (0, 0, (-n) % 4, 0))
        history = 4 * z.size(1)
        blocks = []
        for t in range(0, H, 8):
            start = history + t - 4 * z.size(1)
            nxt = self.predict(z, moves[:, start:history+t+8], shown)
            blocks.append(nxt)
            z = torch.cat([z, nxt], 1)[:, -6:]
        pixels = self.paint(torch.cat(blocks, 1)[:, :(H+3)//4])[:, :H]
        return (pixels * 255).round().clamp(0, 255).byte()

    def dream(self, frames, H, decode="mode", gen=None, passes=1):
        if self.plan is None or H != 1 or decode != "mode" or passes != 1:
            raise ValueError("Use forecast with explicit commands outside the live one-step metric")
        return self.forecast(frames[:, -24:], self.plan, H)


def life(config, seed, out, *, commands, steps=120000, **options):
    view = View(steps, seed)
    model = L.life(config, seed, out, steps=steps, view=view, model_factory=Model,
                   commands=commands, **options)
    np.save(Path(out) / "commands.npy", view.script)
    (Path(out) / "replay.sha256").write_text(view.draws.hexdigest() + "\n")
    return model


def load(path, device="cpu"):
    return C.load(Model, path, device)


if __name__ == "__main__":
    life(**C.life_args(__doc__, commands=dict(type=int, choices=(0, 1), required=True)))
