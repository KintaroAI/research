"""Task 00177. A second decoder learns frame differences or repeats image supervision.

The auxiliary decoder is active only in training. Its losses are half-weighted
on both the reconstructed clips and the predicted block.
"""
import torch
from torch.nn.functional import mse_loss

import clip_train as C
import latent_wm as L


TARGETS = ("change", "repeat")
AUX_WEIGHT = 0.5


class Model(L.Model):
    def __init__(self, cfg):
        if cfg.get("target") not in TARGETS:
            raise ValueError("Choose --target change or repeat")
        if cfg.get("joint") != 1 or cfg.get("two_blocks") or cfg.get("refine_steps"):
            raise ValueError("Use --joint 1 with a single block and a single pass")
        super().__init__(cfg)
        # Draw independent weights after the full baseline. Register under hand so
        # the same optimizer and gradient routing cover both decoders in L.update.
        self.hand.aux = L.Hand(self.cfg["code"], self.cfg["depth"], out=self.clip)

    def auxiliary_targets(self, x):
        """Normalized input [B, T, S, S]. Both targets cover frames 2 through T."""
        if self.cfg["target"] == "repeat":
            return x[:, 1:]
        return (1 + (x[:, 1:] - x[:, :-1])) / 2

    def auxiliary(self, z):
        """Use the same time and channel ordering as the main image decoder."""
        batch, grids = z.shape[:2]
        out = self.hand.aux(z.flatten(0, 1))
        return out.reshape(batch, grids * self.clip, *out.shape[-2:])

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected a window of {self.train_window} frames")
        x = frames.float() / 255
        aux = self.auxiliary_targets(x)
        past = self.codes(frames[:, :-self.block])
        target = self.codes(frames[:, -self.block:])
        z = torch.cat([past, target], 1)
        reconstruction = mse_loss(self.paint(z), x)
        reconstruction = reconstruction + AUX_WEIGHT * mse_loss(self.auxiliary(z)[:, 1:], aux)

        pred = self.block_codes(past)
        self.last["hold"] = mse_loss(past[:, -1:].detach().expand_as(target), target.detach()).item()
        code = mse_loss(pred, target.detach())
        pixels = mse_loss(self.paint(pred), x[:, -self.block:])
        # Include the first predicted transition from the last observation.
        pixels = pixels + AUX_WEIGHT * mse_loss(self.auxiliary(pred), aux[:, -self.block:])
        return reconstruction, code, pixels


def life(config, seed, out, *, target, **options):
    return L.life(config, seed, out, model_factory=Model, target=target, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


def main():
    life(**C.life_args(__doc__, target=dict(choices=TARGETS, required=True)))


if __name__ == "__main__":
    main()
