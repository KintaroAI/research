"""Task 00198. One 16-frame forecast beside four successive four-frame forecasts."""
import torch
from torch.nn.functional import mse_loss

import clip_train as C
import latent_wm as L


MODES = ("guide", "parallel")
CONTEXT = 6         # four-frame grids
STEPS = 4           # fast steps per slow forecast


class Model(L.Model):
    def __init__(self, cfg):
        c = dict(L.DEFAULT, **cfg)
        if c.get("dual") not in MODES:
            raise ValueError("Choose --dual guide or parallel")
        if (c["clip"], c["block"], c["window"], c["tokens"]) != (4, 4, 28, 16):
            raise ValueError("Use --clip 4 --block 4 --window 28 --tokens 16")
        if c["joint"] != 1 or c["two_blocks"] or c["layers"] < 2 or c["layers"] % 2:
            raise ValueError("Use joint training and an even total layer count with --two_blocks 0")

        # Keep both branches under predictor so the standard optimizer sees both.
        depth = c["layers"] // 2
        super().__init__(dict(c, layers=depth))
        self.cfg["layers"] = c["layers"]
        self.train_window = (CONTEXT + STEPS) * self.clip
        self.predictor.slow = L.Predictor(c["code"], self.grid, c["tokens"], CONTEXT + STEPS,
                                          c["d_model"], depth, c["heads"], block=STEPS, wide=c["wide"])

    def cycle(self, past, steps=STEPS):
        """Predict once at the slow rate. Only fast estimates enter the rolling history."""
        if not 1 <= steps <= STEPS:
            raise ValueError("Expected one to four fast steps")
        slow = past[:, -1:] + self.predictor.slow.ahead_block(past)
        fast = []
        for i in range(steps):
            draft = slow[:, i:i+1] if self.cfg["dual"] == "guide" else None
            estimate = past[:, -1:] + self.predictor.ahead_block(past, draft=draft)
            fast.append(estimate)
            past = torch.cat([past, estimate], 1)[:, -CONTEXT:]
        return torch.cat(fast, 1), slow

    def block_codes(self, z, passes=1, gen=None):
        """The first four frames when starting a forecast from a new observation."""
        if passes != 1:
            raise ValueError("One slow forecast per cycle")
        return self.cycle(z, 1)[0]

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected {self.train_window} training frames")
        boundary = CONTEXT * self.clip
        past = self.codes(frames[:, :boundary])
        target = self.codes(frames[:, boundary:])
        x = frames.float() / 255
        rec = mse_loss(self.paint(torch.cat([past, target], 1)), x)
        self.last["hold"] = mse_loss(past[:, -1:].detach().expand_as(target), target.detach()).item()

        # Pool both equally weighted forecast losses in one decoder call.
        fast, slow = self.cycle(past)
        grids = torch.cat([fast, slow], 1)
        code = mse_loss(grids, target.detach().repeat(1, 2, 1, 1, 1))
        pixels = mse_loss(self.paint(grids), x[:, boundary:].repeat(1, 2, 1, 1))
        return rec, code, pixels

    @torch.no_grad()
    def dream(self, frames, H, decode="mode", gen=None, passes=1):
        if decode != "mode" or passes != 1 or H < 1:
            raise ValueError("Use deterministic forecasts of at least one frame")
        past = self.history(frames)
        count = (H + self.clip - 1) // self.clip
        out = []
        for start in range(0, count, STEPS):
            fast, _ = self.cycle(past, min(STEPS, count - start))
            out.append(fast)
            past = torch.cat([past, fast], 1)[:, -CONTEXT:]
        return (self.paint(torch.cat(out, 1))[:, :H] * 255).round().clamp(0, 255).byte()


def life(config, seed, out, *, dual, **options):
    return L.life(config, seed, out, model_factory=Model, dual=dual, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


if __name__ == "__main__":
    life(**C.life_args(__doc__, dual=dict(choices=MODES, required=True)))
