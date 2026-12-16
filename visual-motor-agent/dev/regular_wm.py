"""Task 00181. Perturb the observed grids only while fitting the transformer.

Use Eight's original encoder, predictor, decoder, update and inference methods.
Keep the observed codes intact for reconstruction and the target codes clean.
"""
import torch
from torch.nn.functional import mse_loss

import clip_train as C
import latent_wm as L


MODES = ("mask", "jitter")
MASK_PROB = 1 / 16
JITTER_SD = .05


def draw(mode, shape, *, device="cpu", dtype=torch.float32, generator=None):
    """Draw one mask bit per token or one Gaussian offset per value."""
    if mode == "mask":
        b, t, _, h, w = shape
        return torch.rand((b, t, 1, h, w), device=device, generator=generator) < MASK_PROB
    if mode == "jitter":
        return torch.randn(shape, device=device, dtype=dtype, generator=generator) * JITTER_SD
    raise ValueError("Choose --perturb mask or jitter")


def perturb(z, mode, sample):
    """Apply the same perturbation to the token input and residual base without modifying z."""
    if mode == "mask":
        return z.masked_fill(sample, 0)
    if mode == "jitter":
        return z + sample
    raise ValueError("Choose --perturb mask or jitter")


class Model(L.Model):
    def __init__(self, cfg):
        if cfg.get("perturb") not in MODES:
            raise ValueError("Choose --perturb mask or jitter")
        if cfg.get("joint") != 1 or cfg.get("two_blocks") or cfg.get("refine_steps"):
            raise ValueError("Use --joint 1 with one forecast block and one pass")
        super().__init__(cfg)
        if self.predictor.tokens != self.grid**2:
            raise ValueError("Use one token per spatial position")

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected a window of {self.train_window} frames")
        if not self.training:
            return super().losses(frames)
        x = frames.float() / 255
        past = self.codes(frames[:, :-self.block])
        target = self.codes(frames[:, -self.block:])
        rec = mse_loss(self.paint(torch.cat([past, target], 1)), x)
        self.last["hold"] = mse_loss(past[:, -1:].detach().expand_as(target), target.detach()).item()
        mode = self.cfg["perturb"]
        sample = draw(mode, past.shape, device=past.device, dtype=past.dtype)
        prediction = self.block_codes(perturb(past, mode, sample))
        code = mse_loss(prediction, target.detach())
        pixels = mse_loss(self.paint(prediction), x[:, -self.block:])
        return rec, code, pixels


def life(config, seed, out, *, perturb, **options):
    return L.life(config, seed, out, model_factory=Model, perturb=perturb, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


def main():
    life(**C.life_args(__doc__, perturb=dict(choices=MODES, required=True)))


if __name__ == "__main__":
    main()
